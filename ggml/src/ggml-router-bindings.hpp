#pragma once
#include "ggml-router.h"
#include <map>
#include <set>
#include <string>
#include <vector>

namespace ggml_router {
using router_bindings = std::map<std::string, std::vector<ggml_tensor *>>;

static ggml_tensor * router_root(ggml_tensor * t) {
    while (t->view_src) t = t->view_src;
    return t;
}

// Match both direct device inputs and the scheduler's uploaded copies. Names
// for QSA arrays and feature rows are assigned by the model graph builder.
static router_bindings router_inputs(ggml_backend_t backend, ggml_cgraph * graph) {
    router_bindings inputs;
    std::set<ggml_tensor *> visited;
    const std::string prefix = std::string(ggml_backend_name(backend)) + "#";
    auto collect = [&](ggml_tensor * t) {
        if (!t) return;
        t = router_root(t);
        if (!visited.insert(t).second || !t->buffer || ggml_backend_buffer_is_host(t->buffer)) return;
        std::string name = t->name;
        if (name.compare(0, prefix.size(), prefix) == 0) {
            name = name.substr(prefix.size(), name.rfind('#') - prefix.size());
        } else if (!(t->flags & GGML_TENSOR_FLAG_INPUT)) {
            return;
        }
        inputs[name].push_back(t);
    };
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        auto * node = ggml_graph_node(graph, i);
        for (auto * src : node->src) collect(src);
        collect(node);
    }
    return inputs;
}

static ggml_tensor * router_input(const router_bindings & inputs, const char * name) {
    const auto it = inputs.find(name);
    return it != inputs.end() && !it->second.empty() ? it->second.front() : nullptr;
}

// Captured kernels bind data addresses. Keep each narrow graph's workspace,
// bind inputs to the already uploaded wide arrays and send outputs to the
// native destinations. Restore descriptors immediately after capture.
template <class Capture>
static bool router_capture_suffix(ggml_backend_t backend, ggml_cgraph * graph, ggml_cgraph * wide,
        const router_bindings & wide_inputs, Capture capture) {
    std::map<ggml_tensor *, ggml_tensor *> shared;
    for (const auto & item : router_inputs(backend, graph)) {
        auto it = wide_inputs.find(item.first);
        if (it == wide_inputs.end() || it->second.size() < item.second.size()) return false;
        for (size_t j = 0; j < item.second.size(); ++j) {
            auto * from = item.second[j];
            auto * to = it->second[j];
            if (from->type != to->type || ggml_nbytes(from) > ggml_nbytes(to)) return false;
            shared[from] = to;
        }
    }
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        auto * t = ggml_graph_node(graph, i);
        if (!(t->flags & GGML_TENSOR_FLAG_OUTPUT)) continue;
        auto * to = ggml_graph_get_tensor(wide, t->name);
        if (!to || to->type != t->type || ggml_nbytes(t) > ggml_nbytes(to)) return false;
        auto * from_root = router_root(t);
        auto * to_root = router_root(to);
        const auto from_offset = static_cast<char *>(t->data) - static_cast<char *>(from_root->data);
        const auto to_offset = static_cast<char *>(to->data) - static_cast<char *>(to_root->data);
        if (from_offset != to_offset || ggml_nbytes(from_root) > ggml_nbytes(to_root)) return false;
        auto existing = shared.emplace(from_root, to_root);
        if (!existing.second && existing.first->second->data != to_root->data) return false;
    }
    struct storage { void * data; ggml_backend_buffer_t buffer; };
    std::map<ggml_tensor *, storage> original, replacement;
    auto bind = [&](ggml_tensor * t) {
        if (!t || !t->data) return;
        auto * root = router_root(t);
        auto it = shared.find(root);
        if (it == shared.end() || it->second->data == root->data) return;
        original[t] = {t->data, t->buffer};
        replacement[t] = {static_cast<char *>(it->second->data) + (static_cast<char *>(t->data) - static_cast<char *>(root->data)), it->second->buffer};
    };
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        auto * node = ggml_graph_node(graph, i);
        bind(node);
        for (auto * src : node->src) bind(src);
    }
    auto apply = [](const std::map<ggml_tensor *, storage> & bindings) {
        for (const auto & item : bindings) {
            item.first->data = item.second.data;
            item.first->buffer = item.second.buffer;
        }
    };
    apply(replacement);
    const bool success = capture();
    apply(original);
    return success;
}

} // namespace ggml_router

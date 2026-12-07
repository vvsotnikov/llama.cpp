#pragma once

#include "llama.h"

#include <cassert>
#include <iterator>
#include <vector>

// The latest affordable prefix may depend on draft tokens after the cut.
// If the target accepts through that cut, verify the original tail next.
struct server_router_tail {
    using tokens_type = std::vector<llama_token>;
    using probabilities_type = std::vector<std::vector<llama_token_data>>;

    bool empty() const { return tokens.empty(); }
    void clear() {
        tokens.clear();
        probabilities.clear();
    }

    llama_token limit(tokens_type & draft, probabilities_type & q, size_t width) {
        assert(empty() && width > 0 && draft.size() == q.size());
        if (width > draft.size()) return LLAMA_TOKEN_NULL;
        const llama_token terminal = draft[width - 1];
        tokens.assign(draft.begin() + width, draft.end());
        probabilities.assign(std::make_move_iterator(q.begin() + width), std::make_move_iterator(q.end()));
        draft.resize(width - 1);
        q.resize(width);
        return terminal;
    }

    void finish(llama_token terminal, size_t rows, const tokens_type & accepted) {
        if (accepted.size() != rows || accepted.back() != terminal) clear();
    }

    void resume(tokens_type & draft, probabilities_type & q) {
        assert(!empty() && draft.empty() && q.empty());
        draft.swap(tokens);
        q.swap(probabilities);
    }

private:
    tokens_type tokens;
    probabilities_type probabilities;
};

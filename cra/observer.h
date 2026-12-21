#pragma once

#include "ggml-backend.h"

#include <cstring>
#include <fstream>
#include <vector>

// Read-only diagnostic mode. Each record contains a text header and the final
// token's raw FP32 vector. Never install this callback on a timed run.
struct CraObserver {
    std::ofstream out;
    std::vector<float> row;
    bool invalid = false;
    bool key_only = false;

    static bool select(const char * name) {
        for (const char * site : { "attn_sub_norm-", "attn_out-", "ffn_norm-", "ffn_up-",
                                   "ffn_gate-", "ffn_sub_norm-", "ffn_down-" }) {
            size_t n = std::strlen(site);
            if (std::strncmp(name, site, n) == 0 && name[n] &&
                std::strspn(name + n, "0123456789") == std::strlen(name + n)) {
                return true;
            }
        }
        return false;
    }

    static bool eval(ggml_tensor * t, bool ask, void * data) {
        if (ask) {
            return static_cast<CraObserver *>(data)->key_only ?
                std::strcmp(t->name, "ffn_sub_norm-29") == 0 : select(t->name);
        }
        auto & self = *static_cast<CraObserver *>(data);
        if (t->type != GGML_TYPE_F32 || t->nb[0] != sizeof(float) || t->ne[1] < 1 ||
            t->ne[2] != 1 || t->ne[3] != 1) {
            self.invalid = true;
            return false;
        }
        self.row.resize(t->ne[0]);
        const size_t bytes = self.row.size() * sizeof(float);
        ggml_backend_tensor_get(t, self.row.data(), (t->ne[1] - 1) * t->nb[1], bytes);
        self.out << t->name << ' ' << t->ne[1] << ' ' << t->ne[0] << '\n';
        self.out.write(reinterpret_cast<const char *>(self.row.data()), bytes);
        return bool(self.out);
    }
};

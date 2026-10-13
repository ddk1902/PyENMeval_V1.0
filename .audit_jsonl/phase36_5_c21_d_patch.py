# C21-D aplica parche de traza solo-lectura a la COPIA (original intacto)
from pathlib import Path
C21=Path(r"C:/Users/gomez/PyENMeval_V1.0/phase36_5_c21_src/glmnet-c21")
p=C21/"src/glmnetpp/include/glmnetpp_bits/elnet_point/internal/binomial_two_class.hpp"
t=p.read_text()
old="""        state_t state = base_t::update_irls_invariants(predict_f);
        if (state == state_t::break_) return state_t::break_;"""
new="""        state_t state = base_t::update_irls_invariants(predict_f);
        if (state == state_t::break_) return state_t::break_;
        { const char* _c21f = std::getenv("GLMNET_C21_TRACE");
          if (_c21f) { FILE* _c21fh = std::fopen(_c21f, "a");
            if (_c21fh) { std::fprintf(_c21fh, "C21IRLS b0=%.17g dev=%.17g nlp=%d\\n",
              (double)this->intercept(), (double)this->deviance(), (int)this->passes());
              std::fclose(_c21fh); } } }"""
assert old in t, "ancla no encontrada"
t=t.replace(old,new,1)
old2="#pragma once\n#include <cmath>"
new2="#pragma once\n#include <cmath>\n#include <cstdio>\n#include <cstdlib>"
assert old2 in t
t=t.replace(old2,new2,1)
p.write_text(t)
print("patch-ok")

# C21-I extiende traza: m + alm + b0 + beta libre por ciclo (misma copia)
from pathlib import Path
C21=Path(r"C:/Users/gomez/PyENMeval_V1.0/phase36_5_c21_src/glmnet-c21")
p=C21/"src/glmnetpp/include/glmnetpp_bits/elnet_point/internal/binomial_two_class.hpp"
t=p.read_text()
old="""        { const char* _c21f = std::getenv("GLMNET_C21_TRACE");
          if (_c21f) { FILE* _c21fh = std::fopen(_c21f, "a");
            if (_c21fh) { std::fprintf(_c21fh, "C21IRLS b0=%.17g dev=%.17g nlp=%d\\n",
              (double)this->intercept(), (double)this->deviance(), (int)this->passes());
              std::fclose(_c21fh); } } }"""
new="""        { const char* _c21f = std::getenv("GLMNET_C21_TRACE");
          if (_c21f) { FILE* _c21fh = std::fopen(_c21f, "a");
            if (_c21fh) { std::fprintf(_c21fh, "C21IRLS m=%d alm=%.17g alm0=%.17g b0=%.17g dev=%.17g nlp=%d\\n",
              (int)pack.m, (double)pack.alm, (double)pack.alm0,
              (double)this->intercept(), (double)this->deviance(), (int)this->passes());
              std::fclose(_c21fh); } } }"""
assert old in t
p.write_text(t.replace(old,new,1))
print("patch2-ok")

# C21-L patch3: traza por PASADA del CD (dlx/thr/conv) + coef/gradiente libres
# Solo observacional: getenv+fprintf. No altera operaciones ni orden.
from pathlib import Path
C21 = Path(r"C:/Users/gomez/PyENMeval_V1.0/phase36_5_c21_src/glmnet-c21")

# ---------- (1) elnet_point/base.hpp : traza por pasada de CD ----------
p1 = C21/"src/glmnetpp/include/glmnetpp_bits/elnet_point/base.hpp"
t1 = p1.read_text()

old_inc = "#pragma once\n#include <glmnetpp_bits/util/macros.hpp>"
new_inc = ("#pragma once\n#include <cstdio>\n#include <cstdlib>\n#include <type_traits>\n"
           "#include <glmnetpp_bits/util/macros.hpp>")
assert old_inc in t1, "include ancla no encontrada"
t1 = t1.replace(old_inc, new_inc, 1)

trait = """namespace glmnetpp {

/*
 * C21 (instrumentacion solo-lectura): detecta si beta(k) es escalar
 * (two-class) para poder volcarlo; en multi-clase es una expresion Eigen.
 */
template <class T, class = void>
struct c21_scalar_beta : std::false_type {};
template <class T>
struct c21_scalar_beta<T, std::void_t<decltype(std::declval<const T&>().beta(0))>>
    : std::is_convertible<decltype(std::declval<const T&>().beta(0)), double> {};

"""
old_ns = "namespace glmnetpp {\n"
assert t1.count(old_ns) == 1
t1 = t1.replace(old_ns, trait, 1)

old_fit = """        this->update_intercept();
        if (this->has_converged()) { 
            return util::if_else<do_kkt>("""
new_fit = """        this->update_intercept();
        { const char* _c21f = std::getenv("GLMNET_C21_TRACE");
          if (_c21f) { FILE* _c21fh = std::fopen(_c21f, "a");
            if (_c21fh) {
              std::fprintf(_c21fh,
                "C21PASS nlp=%d dlx=%.17g thr=%.17g conv=%d nin=%d",
                (int)this->passes(), (double)this->convg_measure(), (double)this->thresh(),
                (int)(this->has_converged() ? 1 : 0), (int)this->n_active());
              if constexpr (c21_scalar_beta<internal_t>::value) {
                for (index_t _k = 0; _k < (index_t)this->penalty().size(); ++_k) {
                  if (this->penalty()(_k) <= 0.0)
                    std::fprintf(_c21fh, " bfree%d=%.17g", (int)_k, (double)this->beta(_k));
                }
              }
              std::fprintf(_c21fh, "\\n");
              std::fclose(_c21fh); } } }
        if (this->has_converged()) { 
            return util::if_else<do_kkt>("""
assert old_fit in t1, "fit ancla no encontrada"
t1 = t1.replace(old_fit, new_fit, 1)
p1.write_text(t1)
print("patch3-elnet_point_base ok")

# ---------- (2) binomial_two_class.hpp : gradiente residual de libres ----------
p2 = C21/"src/glmnetpp/include/glmnetpp_bits/elnet_point/internal/binomial_two_class.hpp"
t2 = p2.read_text()
old_tr = """        { const char* _c21f = std::getenv("GLMNET_C21_TRACE");
          if (_c21f) { FILE* _c21fh = std::fopen(_c21f, "a");
            if (_c21fh) { std::fprintf(_c21fh, "C21IRLS m=%d alm=%.17g alm0=%.17g b0=%.17g dev=%.17g nlp=%d\\n",
              (int)pack.m, (double)pack.alm, (double)pack.alm0,
              (double)this->intercept(), (double)this->deviance(), (int)this->passes());
              std::fclose(_c21fh); } } }"""
new_tr = """        { const char* _c21f = std::getenv("GLMNET_C21_TRACE");
          if (_c21f) { FILE* _c21fh = std::fopen(_c21f, "a");
            if (_c21fh) { std::fprintf(_c21fh, "C21IRLS m=%d alm=%.17g alm0=%.17g b0=%.17g dev=%.17g nlp=%d",
              (int)pack.m, (double)pack.alm, (double)pack.alm0,
              (double)this->intercept(), (double)this->deviance(), (int)this->passes());
              for (index_t _k = 0; _k < (index_t)this->penalty().size(); ++_k) {
                if (this->penalty()(_k) <= 0.0)
                  std::fprintf(_c21fh, " free%d=%.17g gfree%d=%.17g",
                    (int)_k, (double)this->beta(_k), (int)_k, (double)this->compute_grad(_k));
              }
              std::fprintf(_c21fh, "\\n");
              std::fclose(_c21fh); } } }"""
assert old_tr in t2, "IRLS traza no encontrada"
t2 = t2.replace(old_tr, new_tr, 1)
p2.write_text(t2)
print("patch3-binomial_two_class ok")

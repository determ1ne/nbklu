#include <cstdint>
#include <complex>

#include <klu.h>
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>

#include "docstrings.h"

namespace nb = nanobind;

namespace {

template <typename Int>
Int* opt_int_ptr(const nb::object& obj) {
  if (obj.is_none()) {
    return nullptr;
  }
  auto arr = nb::cast<nb::ndarray<Int>>(obj);
  return arr.data();
}

template <typename Int>
Int* opt_workspace_ptr(const nb::object& obj) {
  if (obj.is_none()) {
    return nullptr;
  }
  auto arr = nb::cast<nb::ndarray<Int>>(obj);
  return arr.data();
}

double* complex_data_ptr(nb::ndarray<std::complex<double>>& arr) {
  return reinterpret_cast<double*>(arr.data());
}

const double* complex_data_ptr(const nb::ndarray<std::complex<double>>& arr) {
  return reinterpret_cast<const double*>(arr.data());
}

}  // namespace

NB_MODULE(_ext, m) {
  m.doc() = "Raw KLU sparse solver Python bindings";

  nb::class_<klu_common>(m, "Common", doc_klu_common.c_str())
      .def(nb::init<>())
      .def("defaults", &klu_defaults, doc_klu_common_defaults.c_str())
      .def_rw("tol", &klu_common::tol, doc_klu_common_tol.c_str())
      .def_rw("memgrow", &klu_common::memgrow, doc_klu_common_memgrow.c_str())
      .def_rw("initmem_amd", &klu_common::initmem_amd,
              doc_klu_common_initmem_amd.c_str())
      .def_rw("initmem", &klu_common::initmem, doc_klu_common_initmem.c_str())
      .def_rw("maxwork", &klu_common::maxwork, doc_klu_common_maxwork.c_str())
      .def_rw("btf", &klu_common::btf, doc_klu_common_btf.c_str())
      .def_rw("ordering", &klu_common::ordering,
              doc_klu_common_ordering.c_str())
      .def_rw("scale", &klu_common::scale, doc_klu_common_scale.c_str())
      .def_rw("halt_if_singular", &klu_common::halt_if_singular,
              doc_klu_common_halt_if_singular.c_str())
      .def_rw("status", &klu_common::status, doc_klu_common_status.c_str())
      .def_rw("nrealloc", &klu_common::nrealloc,
              doc_klu_common_nrealloc.c_str())
      .def_rw("structural_rank", &klu_common::structural_rank,
              doc_klu_common_structural_rank.c_str())
      .def_rw("numerical_rank", &klu_common::numerical_rank,
              doc_klu_common_numerical_rank.c_str())
      .def_rw("singular_col", &klu_common::singular_col,
              doc_klu_common_singular_col.c_str())
      .def_rw("noffdiag", &klu_common::noffdiag,
              doc_klu_common_noffdiag.c_str())
      .def_rw("flops", &klu_common::flops, doc_klu_common_flops.c_str())
      .def_rw("rcond", &klu_common::rcond, doc_klu_common_rcond.c_str())
      .def_rw("condest", &klu_common::condest, doc_klu_common_condest.c_str())
      .def_rw("rgrowth", &klu_common::rgrowth, doc_klu_common_rgrowth.c_str())
      .def_rw("work", &klu_common::work, doc_klu_common_work.c_str())
      .def_rw("memusage", &klu_common::memusage,
              doc_klu_common_memusage.c_str())
      .def_rw("mempeak", &klu_common::mempeak, doc_klu_common_mempeak.c_str());

  nb::class_<klu_l_common>(m, "LCommon")
      .def(nb::init<>())
      .def("defaults", &klu_l_defaults)
      .def_rw("tol", &klu_l_common::tol)
      .def_rw("memgrow", &klu_l_common::memgrow)
      .def_rw("initmem_amd", &klu_l_common::initmem_amd)
      .def_rw("initmem", &klu_l_common::initmem)
      .def_rw("maxwork", &klu_l_common::maxwork)
      .def_rw("btf", &klu_l_common::btf)
      .def_rw("ordering", &klu_l_common::ordering)
      .def_rw("scale", &klu_l_common::scale)
      .def_rw("halt_if_singular", &klu_l_common::halt_if_singular)
      .def_rw("status", &klu_l_common::status)
      .def_rw("nrealloc", &klu_l_common::nrealloc)
      .def_rw("structural_rank", &klu_l_common::structural_rank)
      .def_rw("numerical_rank", &klu_l_common::numerical_rank)
      .def_rw("singular_col", &klu_l_common::singular_col)
      .def_rw("noffdiag", &klu_l_common::noffdiag)
      .def_rw("flops", &klu_l_common::flops)
      .def_rw("rcond", &klu_l_common::rcond)
      .def_rw("condest", &klu_l_common::condest)
      .def_rw("rgrowth", &klu_l_common::rgrowth)
      .def_rw("work", &klu_l_common::work)
      .def_rw("memusage", &klu_l_common::memusage)
      .def_rw("mempeak", &klu_l_common::mempeak);

  nb::class_<klu_symbolic>(m, "Symbolic", doc_klu_symbolic.c_str())
      .def("free", [](klu_symbolic* self, klu_common* common) {
        return klu_free_symbolic(&self, common);
      })
      .def_rw("symmetry", &klu_symbolic::symmetry,
              doc_klu_symbolic_symmetry.c_str())
      .def_rw("est_flops", &klu_symbolic::est_flops,
              doc_klu_symbolic_est_flops.c_str())
      .def_rw("lnz", &klu_symbolic::lnz, doc_klu_symbolic_lnz.c_str())
      .def_rw("unz", &klu_symbolic::unz, doc_klu_symbolic_unz.c_str())
      .def_rw("n", &klu_symbolic::n, doc_klu_symbolic_n.c_str())
      .def_rw("nz", &klu_symbolic::nz, doc_klu_symbolic_nz.c_str())
      .def_rw("nzoff", &klu_symbolic::nzoff, doc_klu_symbolic_nzoff.c_str())
      .def_rw("nblocks", &klu_symbolic::nblocks,
              doc_klu_symbolic_nblocks.c_str())
      .def_rw("maxblock", &klu_symbolic::maxblock,
              doc_klu_symbolic_maxblock.c_str())
      .def_rw("ordering", &klu_symbolic::ordering,
              doc_klu_symbolic_ordering.c_str())
      .def_rw("do_btf", &klu_symbolic::do_btf, doc_klu_symbolic_do_btf.c_str())
      .def_rw("structural_rank", &klu_symbolic::structural_rank,
              doc_klu_symbolic_structural_rank.c_str());

  nb::class_<klu_l_symbolic>(m, "LSymbolic")
      .def("free", [](klu_l_symbolic* self, klu_l_common* common) {
        return klu_l_free_symbolic(&self, common);
      })
      .def_rw("symmetry", &klu_l_symbolic::symmetry)
      .def_rw("est_flops", &klu_l_symbolic::est_flops)
      .def_rw("lnz", &klu_l_symbolic::lnz)
      .def_rw("unz", &klu_l_symbolic::unz)
      .def_rw("n", &klu_l_symbolic::n)
      .def_rw("nz", &klu_l_symbolic::nz)
      .def_rw("nzoff", &klu_l_symbolic::nzoff)
      .def_rw("nblocks", &klu_l_symbolic::nblocks)
      .def_rw("maxblock", &klu_l_symbolic::maxblock)
      .def_rw("ordering", &klu_l_symbolic::ordering)
      .def_rw("do_btf", &klu_l_symbolic::do_btf)
      .def_rw("structural_rank", &klu_l_symbolic::structural_rank);

  nb::class_<klu_numeric>(m, "Numeric")
      .def("free", [](klu_numeric* self, klu_common* common) {
        return klu_free_numeric(&self, common);
      })
      .def_rw("n", &klu_numeric::n, doc_klu_numeric_n.c_str())
      .def_rw("nblocks", &klu_numeric::nblocks, doc_klu_numeric_nblocks.c_str())
      .def_rw("lnz", &klu_numeric::lnz, doc_klu_numeric_lnz.c_str())
      .def_rw("unz", &klu_numeric::unz, doc_klu_numeric_unz.c_str())
      .def_rw("max_lnz_block", &klu_numeric::max_lnz_block,
              doc_klu_numeric_max_lnz_block.c_str())
      .def_rw("max_unz_block", &klu_numeric::max_unz_block,
              doc_klu_numeric_max_unz_block.c_str())
      .def_rw("nzoff", &klu_numeric::nzoff, doc_klu_numeric_nzoff.c_str());

  nb::class_<klu_l_numeric>(m, "LNumeric")
      .def("free", [](klu_l_numeric* self, klu_l_common* common) {
        return klu_l_free_numeric(&self, common);
      })
      .def_rw("n", &klu_l_numeric::n)
      .def_rw("nblocks", &klu_l_numeric::nblocks)
      .def_rw("lnz", &klu_l_numeric::lnz)
      .def_rw("unz", &klu_l_numeric::unz)
      .def_rw("max_lnz_block", &klu_l_numeric::max_lnz_block)
      .def_rw("max_unz_block", &klu_l_numeric::max_unz_block)
      .def_rw("nzoff", &klu_l_numeric::nzoff);

  m.attr("KLU_OK") = KLU_OK;
  m.attr("KLU_SINGULAR") = KLU_SINGULAR;
  m.attr("KLU_OUT_OF_MEMORY") = KLU_OUT_OF_MEMORY;
  m.attr("KLU_INVALID") = KLU_INVALID;
  m.attr("KLU_TOO_LARGE") = KLU_TOO_LARGE;

  m.def("analyze",
        [](int32_t n, const nb::ndarray<int32_t>& Ap,
           const nb::ndarray<int32_t>& Ai, klu_common* common) {
          return klu_analyze(n, const_cast<int32_t*>(Ap.data()),
                             const_cast<int32_t*>(Ai.data()), common);
        },
        nb::arg("n"), nb::arg("Ap"), nb::arg("Ai"), nb::arg("common"),
        doc_klu_analyze.c_str());

  m.def("l_analyze",
        [](int64_t n, const nb::ndarray<int64_t>& Ap,
           const nb::ndarray<int64_t>& Ai, klu_l_common* common) {
          return klu_l_analyze(n, const_cast<int64_t*>(Ap.data()),
                               const_cast<int64_t*>(Ai.data()), common);
        },
        nb::arg("n"), nb::arg("Ap"), nb::arg("Ai"), nb::arg("common"));

  m.def("analyze_given",
        [](int32_t n, const nb::ndarray<int32_t>& Ap,
           const nb::ndarray<int32_t>& Ai, const nb::object& Puser,
           const nb::object& Quser, klu_common* common) {
          return klu_analyze_given(n, const_cast<int32_t*>(Ap.data()),
                                   const_cast<int32_t*>(Ai.data()),
                                   opt_int_ptr<int32_t>(Puser),
                                   opt_int_ptr<int32_t>(Quser), common);
        },
        nb::arg("n"), nb::arg("Ap"), nb::arg("Ai"), nb::arg("Puser") = nb::none(),
        nb::arg("Quser") = nb::none(), nb::arg("common"),
        doc_klu_analyze_given.c_str());

  m.def("l_analyze_given",
        [](int64_t n, const nb::ndarray<int64_t>& Ap,
           const nb::ndarray<int64_t>& Ai, const nb::object& Puser,
           const nb::object& Quser, klu_l_common* common) {
          return klu_l_analyze_given(n, const_cast<int64_t*>(Ap.data()),
                                     const_cast<int64_t*>(Ai.data()),
                                     opt_int_ptr<int64_t>(Puser),
                                     opt_int_ptr<int64_t>(Quser), common);
        },
        nb::arg("n"), nb::arg("Ap"), nb::arg("Ai"), nb::arg("Puser") = nb::none(),
        nb::arg("Quser") = nb::none(), nb::arg("common"));

  m.def("factor",
        [](const nb::ndarray<int32_t>& Ap, const nb::ndarray<int32_t>& Ai,
           const nb::ndarray<double>& Ax, klu_symbolic* symbolic,
           klu_common* common) {
          return klu_factor(const_cast<int32_t*>(Ap.data()),
                            const_cast<int32_t*>(Ai.data()),
                            const_cast<double*>(Ax.data()), symbolic, common);
        },
        nb::arg("Ap"), nb::arg("Ai"), nb::arg("Ax"), nb::arg("symbolic"),
        nb::arg("common"), doc_klu_factor.c_str());

  m.def("z_factor",
        [](const nb::ndarray<int32_t>& Ap, const nb::ndarray<int32_t>& Ai,
           const nb::ndarray<double>& Ax, klu_symbolic* symbolic,
           klu_common* common) {
          return klu_z_factor(const_cast<int32_t*>(Ap.data()),
                              const_cast<int32_t*>(Ai.data()),
                              const_cast<double*>(Ax.data()), symbolic, common);
        },
        nb::arg("Ap"), nb::arg("Ai"), nb::arg("Ax"), nb::arg("symbolic"),
        nb::arg("common"));

  m.def("z_factor",
        [](const nb::ndarray<int32_t>& Ap, const nb::ndarray<int32_t>& Ai,
           const nb::ndarray<std::complex<double>>& Ax, klu_symbolic* symbolic,
           klu_common* common) {
          return klu_z_factor(const_cast<int32_t*>(Ap.data()),
                              const_cast<int32_t*>(Ai.data()),
                              const_cast<double*>(complex_data_ptr(Ax)), symbolic,
                              common);
        },
        nb::arg("Ap"), nb::arg("Ai"), nb::arg("Ax"), nb::arg("symbolic"),
        nb::arg("common"));

  m.def("l_factor",
        [](const nb::ndarray<int64_t>& Ap, const nb::ndarray<int64_t>& Ai,
           const nb::ndarray<double>& Ax, klu_l_symbolic* symbolic,
           klu_l_common* common) {
          return klu_l_factor(const_cast<int64_t*>(Ap.data()),
                              const_cast<int64_t*>(Ai.data()),
                              const_cast<double*>(Ax.data()), symbolic, common);
        },
        nb::arg("Ap"), nb::arg("Ai"), nb::arg("Ax"), nb::arg("symbolic"),
        nb::arg("common"));

  m.def("zl_factor",
        [](const nb::ndarray<int64_t>& Ap, const nb::ndarray<int64_t>& Ai,
           const nb::ndarray<double>& Ax, klu_l_symbolic* symbolic,
           klu_l_common* common) {
          return klu_zl_factor(const_cast<int64_t*>(Ap.data()),
                               const_cast<int64_t*>(Ai.data()),
                               const_cast<double*>(Ax.data()), symbolic, common);
        },
        nb::arg("Ap"), nb::arg("Ai"), nb::arg("Ax"), nb::arg("symbolic"),
        nb::arg("common"));

  m.def("zl_factor",
        [](const nb::ndarray<int64_t>& Ap, const nb::ndarray<int64_t>& Ai,
           const nb::ndarray<std::complex<double>>& Ax, klu_l_symbolic* symbolic,
           klu_l_common* common) {
          return klu_zl_factor(const_cast<int64_t*>(Ap.data()),
                               const_cast<int64_t*>(Ai.data()),
                               const_cast<double*>(complex_data_ptr(Ax)), symbolic,
                               common);
        },
        nb::arg("Ap"), nb::arg("Ai"), nb::arg("Ax"), nb::arg("symbolic"),
        nb::arg("common"));

  m.def("solve",
        [](klu_symbolic* symbolic, klu_numeric* numeric, int32_t ldim,
           int32_t nrhs, nb::ndarray<double>& B, klu_common* common) {
          return klu_solve(symbolic, numeric, ldim, nrhs, B.data(), common);
        },
        nb::arg("symbolic"), nb::arg("numeric"), nb::arg("ldim"),
        nb::arg("nrhs"), nb::arg("B"), nb::arg("common"),
        doc_klu_solve.c_str());

  m.def("z_solve",
        [](klu_symbolic* symbolic, klu_numeric* numeric, int32_t ldim,
           int32_t nrhs, nb::ndarray<double>& B, klu_common* common) {
          return klu_z_solve(symbolic, numeric, ldim, nrhs, B.data(), common);
        },
        nb::arg("symbolic"), nb::arg("numeric"), nb::arg("ldim"),
        nb::arg("nrhs"), nb::arg("B"), nb::arg("common"));

  m.def("z_solve",
        [](klu_symbolic* symbolic, klu_numeric* numeric, int32_t ldim,
           int32_t nrhs, nb::ndarray<std::complex<double>>& B,
           klu_common* common) {
          return klu_z_solve(symbolic, numeric, ldim, nrhs, complex_data_ptr(B),
                             common);
        },
        nb::arg("symbolic"), nb::arg("numeric"), nb::arg("ldim"),
        nb::arg("nrhs"), nb::arg("B"), nb::arg("common"));

  m.def("l_solve",
        [](klu_l_symbolic* symbolic, klu_l_numeric* numeric, int64_t ldim,
           int64_t nrhs, nb::ndarray<double>& B, klu_l_common* common) {
          return klu_l_solve(symbolic, numeric, ldim, nrhs, B.data(), common);
        },
        nb::arg("symbolic"), nb::arg("numeric"), nb::arg("ldim"),
        nb::arg("nrhs"), nb::arg("B"), nb::arg("common"));

  m.def("zl_solve",
        [](klu_l_symbolic* symbolic, klu_l_numeric* numeric, int64_t ldim,
           int64_t nrhs, nb::ndarray<double>& B, klu_l_common* common) {
          return klu_zl_solve(symbolic, numeric, ldim, nrhs, B.data(), common);
        },
        nb::arg("symbolic"), nb::arg("numeric"), nb::arg("ldim"),
        nb::arg("nrhs"), nb::arg("B"), nb::arg("common"));

  m.def("zl_solve",
        [](klu_l_symbolic* symbolic, klu_l_numeric* numeric, int64_t ldim,
           int64_t nrhs, nb::ndarray<std::complex<double>>& B,
           klu_l_common* common) {
          return klu_zl_solve(symbolic, numeric, ldim, nrhs, complex_data_ptr(B),
                              common);
        },
        nb::arg("symbolic"), nb::arg("numeric"), nb::arg("ldim"),
        nb::arg("nrhs"), nb::arg("B"), nb::arg("common"));

  m.def("tsolve",
        [](klu_symbolic* symbolic, klu_numeric* numeric, int32_t ldim,
           int32_t nrhs, nb::ndarray<double>& B, klu_common* common) {
          return klu_tsolve(symbolic, numeric, ldim, nrhs, B.data(), common);
        },
        nb::arg("symbolic"), nb::arg("numeric"), nb::arg("ldim"),
        nb::arg("nrhs"), nb::arg("B"), nb::arg("common"),
        doc_klu_tsolve.c_str());

  m.def("z_tsolve",
        [](klu_symbolic* symbolic, klu_numeric* numeric, int32_t ldim,
           int32_t nrhs, nb::ndarray<double>& B, int conj_solve,
           klu_common* common) {
          return klu_z_tsolve(symbolic, numeric, ldim, nrhs, B.data(),
                              conj_solve, common);
        },
        nb::arg("symbolic"), nb::arg("numeric"), nb::arg("ldim"),
        nb::arg("nrhs"), nb::arg("B"), nb::arg("conj_solve") = 0,
        nb::arg("common"));

  m.def("z_tsolve",
        [](klu_symbolic* symbolic, klu_numeric* numeric, int32_t ldim,
           int32_t nrhs, nb::ndarray<std::complex<double>>& B, int conj_solve,
           klu_common* common) {
          return klu_z_tsolve(symbolic, numeric, ldim, nrhs, complex_data_ptr(B),
                              conj_solve, common);
        },
        nb::arg("symbolic"), nb::arg("numeric"), nb::arg("ldim"),
        nb::arg("nrhs"), nb::arg("B"), nb::arg("conj_solve") = 0,
        nb::arg("common"));

  m.def("l_tsolve",
        [](klu_l_symbolic* symbolic, klu_l_numeric* numeric, int64_t ldim,
           int64_t nrhs, nb::ndarray<double>& B, klu_l_common* common) {
          return klu_l_tsolve(symbolic, numeric, ldim, nrhs, B.data(), common);
        },
        nb::arg("symbolic"), nb::arg("numeric"), nb::arg("ldim"),
        nb::arg("nrhs"), nb::arg("B"), nb::arg("common"));

  m.def("zl_tsolve",
        [](klu_l_symbolic* symbolic, klu_l_numeric* numeric, int64_t ldim,
           int64_t nrhs, nb::ndarray<double>& B, int conj_solve,
           klu_l_common* common) {
          return klu_zl_tsolve(symbolic, numeric, ldim, nrhs, B.data(),
                               conj_solve, common);
        },
        nb::arg("symbolic"), nb::arg("numeric"), nb::arg("ldim"),
        nb::arg("nrhs"), nb::arg("B"), nb::arg("conj_solve") = 0,
        nb::arg("common"));

  m.def("zl_tsolve",
        [](klu_l_symbolic* symbolic, klu_l_numeric* numeric, int64_t ldim,
           int64_t nrhs, nb::ndarray<std::complex<double>>& B, int conj_solve,
           klu_l_common* common) {
          return klu_zl_tsolve(symbolic, numeric, ldim, nrhs, complex_data_ptr(B),
                               conj_solve, common);
        },
        nb::arg("symbolic"), nb::arg("numeric"), nb::arg("ldim"),
        nb::arg("nrhs"), nb::arg("B"), nb::arg("conj_solve") = 0,
        nb::arg("common"));

  m.def("refactor",
        [](const nb::ndarray<int32_t>& Ap, const nb::ndarray<int32_t>& Ai,
           const nb::ndarray<double>& Ax, klu_symbolic* symbolic,
           klu_numeric* numeric, klu_common* common) {
          return klu_refactor(const_cast<int32_t*>(Ap.data()),
                              const_cast<int32_t*>(Ai.data()),
                              const_cast<double*>(Ax.data()), symbolic, numeric,
                              common);
        },
        nb::arg("Ap"), nb::arg("Ai"), nb::arg("Ax"), nb::arg("symbolic"),
        nb::arg("numeric"), nb::arg("common"), doc_klu_refactor.c_str());

  m.def("z_refactor",
        [](const nb::ndarray<int32_t>& Ap, const nb::ndarray<int32_t>& Ai,
           const nb::ndarray<double>& Ax, klu_symbolic* symbolic,
           klu_numeric* numeric, klu_common* common) {
          return klu_z_refactor(const_cast<int32_t*>(Ap.data()),
                                const_cast<int32_t*>(Ai.data()),
                                const_cast<double*>(Ax.data()), symbolic, numeric,
                                common);
        },
        nb::arg("Ap"), nb::arg("Ai"), nb::arg("Ax"), nb::arg("symbolic"),
        nb::arg("numeric"), nb::arg("common"));

  m.def("z_refactor",
        [](const nb::ndarray<int32_t>& Ap, const nb::ndarray<int32_t>& Ai,
           const nb::ndarray<std::complex<double>>& Ax, klu_symbolic* symbolic,
           klu_numeric* numeric, klu_common* common) {
          return klu_z_refactor(const_cast<int32_t*>(Ap.data()),
                                const_cast<int32_t*>(Ai.data()),
                                const_cast<double*>(complex_data_ptr(Ax)),
                                symbolic, numeric, common);
        },
        nb::arg("Ap"), nb::arg("Ai"), nb::arg("Ax"), nb::arg("symbolic"),
        nb::arg("numeric"), nb::arg("common"));

  m.def("l_refactor",
        [](const nb::ndarray<int64_t>& Ap, const nb::ndarray<int64_t>& Ai,
           const nb::ndarray<double>& Ax, klu_l_symbolic* symbolic,
           klu_l_numeric* numeric, klu_l_common* common) {
          return klu_l_refactor(const_cast<int64_t*>(Ap.data()),
                                const_cast<int64_t*>(Ai.data()),
                                const_cast<double*>(Ax.data()), symbolic, numeric,
                                common);
        },
        nb::arg("Ap"), nb::arg("Ai"), nb::arg("Ax"), nb::arg("symbolic"),
        nb::arg("numeric"), nb::arg("common"));

  m.def("zl_refactor",
        [](const nb::ndarray<int64_t>& Ap, const nb::ndarray<int64_t>& Ai,
           const nb::ndarray<double>& Ax, klu_l_symbolic* symbolic,
           klu_l_numeric* numeric, klu_l_common* common) {
          return klu_zl_refactor(const_cast<int64_t*>(Ap.data()),
                                 const_cast<int64_t*>(Ai.data()),
                                 const_cast<double*>(Ax.data()), symbolic, numeric,
                                 common);
        },
        nb::arg("Ap"), nb::arg("Ai"), nb::arg("Ax"), nb::arg("symbolic"),
        nb::arg("numeric"), nb::arg("common"));

  m.def("zl_refactor",
        [](const nb::ndarray<int64_t>& Ap, const nb::ndarray<int64_t>& Ai,
           const nb::ndarray<std::complex<double>>& Ax, klu_l_symbolic* symbolic,
           klu_l_numeric* numeric, klu_l_common* common) {
          return klu_zl_refactor(const_cast<int64_t*>(Ap.data()),
                                 const_cast<int64_t*>(Ai.data()),
                                 const_cast<double*>(complex_data_ptr(Ax)),
                                 symbolic, numeric, common);
        },
        nb::arg("Ap"), nb::arg("Ai"), nb::arg("Ax"), nb::arg("symbolic"),
        nb::arg("numeric"), nb::arg("common"));

  m.def("free_symbolic",
        [](klu_symbolic* symbolic, klu_common* common) {
          return klu_free_symbolic(&symbolic, common);
        },
        nb::arg("symbolic"), nb::arg("common"));

  m.def("l_free_symbolic",
        [](klu_l_symbolic* symbolic, klu_l_common* common) {
          return klu_l_free_symbolic(&symbolic, common);
        },
        nb::arg("symbolic"), nb::arg("common"));

  m.def("free_numeric",
        [](klu_numeric* numeric, klu_common* common) {
          return klu_free_numeric(&numeric, common);
        },
        nb::arg("numeric"), nb::arg("common"));

  m.def("z_free_numeric",
        [](klu_numeric* numeric, klu_common* common) {
          return klu_z_free_numeric(&numeric, common);
        },
        nb::arg("numeric"), nb::arg("common"));

  m.def("l_free_numeric",
        [](klu_l_numeric* numeric, klu_l_common* common) {
          return klu_l_free_numeric(&numeric, common);
        },
        nb::arg("numeric"), nb::arg("common"));

  m.def("zl_free_numeric",
        [](klu_l_numeric* numeric, klu_l_common* common) {
          return klu_zl_free_numeric(&numeric, common);
        },
        nb::arg("numeric"), nb::arg("common"));

  m.def("sort",
        [](klu_symbolic* symbolic, klu_numeric* numeric, klu_common* common) {
          return klu_sort(symbolic, numeric, common);
        },
        nb::arg("symbolic"), nb::arg("numeric"), nb::arg("common"),
        doc_klu_sort.c_str());

  m.def("z_sort",
        [](klu_symbolic* symbolic, klu_numeric* numeric, klu_common* common) {
          return klu_z_sort(symbolic, numeric, common);
        },
        nb::arg("symbolic"), nb::arg("numeric"), nb::arg("common"));

  m.def("l_sort",
        [](klu_l_symbolic* symbolic, klu_l_numeric* numeric,
           klu_l_common* common) { return klu_l_sort(symbolic, numeric, common); },
        nb::arg("symbolic"), nb::arg("numeric"), nb::arg("common"));

  m.def("zl_sort",
        [](klu_l_symbolic* symbolic, klu_l_numeric* numeric,
           klu_l_common* common) { return klu_zl_sort(symbolic, numeric, common); },
        nb::arg("symbolic"), nb::arg("numeric"), nb::arg("common"));

  m.def("flops",
        [](klu_symbolic* symbolic, klu_numeric* numeric, klu_common* common) {
          return klu_flops(symbolic, numeric, common);
        },
        nb::arg("symbolic"), nb::arg("numeric"), nb::arg("common"),
        doc_klu_flops.c_str());

  m.def("z_flops",
        [](klu_symbolic* symbolic, klu_numeric* numeric, klu_common* common) {
          return klu_z_flops(symbolic, numeric, common);
        },
        nb::arg("symbolic"), nb::arg("numeric"), nb::arg("common"));

  m.def("l_flops",
        [](klu_l_symbolic* symbolic, klu_l_numeric* numeric,
           klu_l_common* common) { return klu_l_flops(symbolic, numeric, common); },
        nb::arg("symbolic"), nb::arg("numeric"), nb::arg("common"));

  m.def("zl_flops",
        [](klu_l_symbolic* symbolic, klu_l_numeric* numeric,
           klu_l_common* common) { return klu_zl_flops(symbolic, numeric, common); },
        nb::arg("symbolic"), nb::arg("numeric"), nb::arg("common"));

  m.def("rgrowth",
        [](nb::ndarray<int32_t> Ap, nb::ndarray<int32_t> Ai,
           nb::ndarray<double> Ax, klu_symbolic* symbolic, klu_numeric* numeric,
           klu_common* common) {
          return klu_rgrowth(Ap.data(), Ai.data(), Ax.data(), symbolic, numeric,
                             common);
        },
        nb::arg("Ap"), nb::arg("Ai"), nb::arg("Ax"), nb::arg("symbolic"),
        nb::arg("numeric"), nb::arg("common"), doc_klu_rgrowth.c_str());

  m.def("z_rgrowth",
        [](nb::ndarray<int32_t> Ap, nb::ndarray<int32_t> Ai,
           nb::ndarray<double> Ax, klu_symbolic* symbolic, klu_numeric* numeric,
           klu_common* common) {
          return klu_z_rgrowth(Ap.data(), Ai.data(), Ax.data(), symbolic, numeric,
                               common);
        },
        nb::arg("Ap"), nb::arg("Ai"), nb::arg("Ax"), nb::arg("symbolic"),
        nb::arg("numeric"), nb::arg("common"));

  m.def("z_rgrowth",
        [](nb::ndarray<int32_t> Ap, nb::ndarray<int32_t> Ai,
           nb::ndarray<std::complex<double>> Ax, klu_symbolic* symbolic,
           klu_numeric* numeric, klu_common* common) {
          return klu_z_rgrowth(Ap.data(), Ai.data(), complex_data_ptr(Ax), symbolic,
                               numeric, common);
        },
        nb::arg("Ap"), nb::arg("Ai"), nb::arg("Ax"), nb::arg("symbolic"),
        nb::arg("numeric"), nb::arg("common"));

  m.def("l_rgrowth",
        [](nb::ndarray<int64_t> Ap, nb::ndarray<int64_t> Ai,
           nb::ndarray<double> Ax, klu_l_symbolic* symbolic,
           klu_l_numeric* numeric, klu_l_common* common) {
          return klu_l_rgrowth(Ap.data(), Ai.data(), Ax.data(), symbolic, numeric,
                               common);
        },
        nb::arg("Ap"), nb::arg("Ai"), nb::arg("Ax"), nb::arg("symbolic"),
        nb::arg("numeric"), nb::arg("common"));

  m.def("zl_rgrowth",
        [](nb::ndarray<int64_t> Ap, nb::ndarray<int64_t> Ai,
           nb::ndarray<double> Ax, klu_l_symbolic* symbolic,
           klu_l_numeric* numeric, klu_l_common* common) {
          return klu_zl_rgrowth(Ap.data(), Ai.data(), Ax.data(), symbolic, numeric,
                                common);
        },
        nb::arg("Ap"), nb::arg("Ai"), nb::arg("Ax"), nb::arg("symbolic"),
        nb::arg("numeric"), nb::arg("common"));

  m.def("zl_rgrowth",
        [](nb::ndarray<int64_t> Ap, nb::ndarray<int64_t> Ai,
           nb::ndarray<std::complex<double>> Ax, klu_l_symbolic* symbolic,
           klu_l_numeric* numeric, klu_l_common* common) {
          return klu_zl_rgrowth(Ap.data(), Ai.data(), complex_data_ptr(Ax),
                                symbolic, numeric, common);
        },
        nb::arg("Ap"), nb::arg("Ai"), nb::arg("Ax"), nb::arg("symbolic"),
        nb::arg("numeric"), nb::arg("common"));

  m.def("condest",
        [](nb::ndarray<int32_t> Ap, nb::ndarray<double> Ax,
           klu_symbolic* symbolic, klu_numeric* numeric, klu_common* common) {
          return klu_condest(Ap.data(), Ax.data(), symbolic, numeric, common);
        },
        nb::arg("Ap"), nb::arg("Ax"), nb::arg("symbolic"), nb::arg("numeric"),
        nb::arg("common"), doc_klu_condest.c_str());

  m.def("z_condest",
        [](nb::ndarray<int32_t> Ap, nb::ndarray<double> Ax,
           klu_symbolic* symbolic, klu_numeric* numeric, klu_common* common) {
          return klu_z_condest(Ap.data(), Ax.data(), symbolic, numeric, common);
        },
        nb::arg("Ap"), nb::arg("Ax"), nb::arg("symbolic"), nb::arg("numeric"),
        nb::arg("common"));

  m.def("z_condest",
        [](nb::ndarray<int32_t> Ap, nb::ndarray<std::complex<double>> Ax,
           klu_symbolic* symbolic, klu_numeric* numeric, klu_common* common) {
          return klu_z_condest(Ap.data(), complex_data_ptr(Ax), symbolic, numeric,
                               common);
        },
        nb::arg("Ap"), nb::arg("Ax"), nb::arg("symbolic"), nb::arg("numeric"),
        nb::arg("common"));

  m.def("l_condest",
        [](nb::ndarray<int64_t> Ap, nb::ndarray<double> Ax,
           klu_l_symbolic* symbolic, klu_l_numeric* numeric,
           klu_l_common* common) {
          return klu_l_condest(Ap.data(), Ax.data(), symbolic, numeric, common);
        },
        nb::arg("Ap"), nb::arg("Ax"), nb::arg("symbolic"), nb::arg("numeric"),
        nb::arg("common"));

  m.def("zl_condest",
        [](nb::ndarray<int64_t> Ap, nb::ndarray<double> Ax,
           klu_l_symbolic* symbolic, klu_l_numeric* numeric,
           klu_l_common* common) {
          return klu_zl_condest(Ap.data(), Ax.data(), symbolic, numeric, common);
        },
        nb::arg("Ap"), nb::arg("Ax"), nb::arg("symbolic"), nb::arg("numeric"),
        nb::arg("common"));

  m.def("zl_condest",
        [](nb::ndarray<int64_t> Ap, nb::ndarray<std::complex<double>> Ax,
           klu_l_symbolic* symbolic, klu_l_numeric* numeric,
           klu_l_common* common) {
          return klu_zl_condest(Ap.data(), complex_data_ptr(Ax), symbolic, numeric,
                                common);
        },
        nb::arg("Ap"), nb::arg("Ax"), nb::arg("symbolic"), nb::arg("numeric"),
        nb::arg("common"));

  m.def("rcond",
        [](klu_symbolic* symbolic, klu_numeric* numeric, klu_common* common) {
          return klu_rcond(symbolic, numeric, common);
        },
        nb::arg("symbolic"), nb::arg("numeric"), nb::arg("common"),
        doc_klu_rcond.c_str());

  m.def("z_rcond",
        [](klu_symbolic* symbolic, klu_numeric* numeric, klu_common* common) {
          return klu_z_rcond(symbolic, numeric, common);
        },
        nb::arg("symbolic"), nb::arg("numeric"), nb::arg("common"));

  m.def("l_rcond",
        [](klu_l_symbolic* symbolic, klu_l_numeric* numeric,
           klu_l_common* common) { return klu_l_rcond(symbolic, numeric, common); },
        nb::arg("symbolic"), nb::arg("numeric"), nb::arg("common"));

  m.def("zl_rcond",
        [](klu_l_symbolic* symbolic, klu_l_numeric* numeric,
           klu_l_common* common) { return klu_zl_rcond(symbolic, numeric, common); },
        nb::arg("symbolic"), nb::arg("numeric"), nb::arg("common"));

  m.def("scale",
        [](int32_t scale, int32_t n, nb::ndarray<int32_t> Ap,
           nb::ndarray<int32_t> Ai, nb::ndarray<double> Ax,
           nb::ndarray<double> Rs, const nb::object& W, klu_common* common) {
          return klu_scale(scale, n, Ap.data(), Ai.data(), Ax.data(), Rs.data(),
                           opt_workspace_ptr<int32_t>(W), common);
        },
        nb::arg("scale"), nb::arg("n"), nb::arg("Ap"), nb::arg("Ai"),
        nb::arg("Ax"), nb::arg("Rs"), nb::arg("W") = nb::none(),
        nb::arg("common"), doc_klu_scale.c_str());

  m.def("z_scale",
        [](int32_t scale, int32_t n, nb::ndarray<int32_t> Ap,
           nb::ndarray<int32_t> Ai, nb::ndarray<double> Ax,
           nb::ndarray<double> Rs, const nb::object& W, klu_common* common) {
          return klu_z_scale(scale, n, Ap.data(), Ai.data(), Ax.data(), Rs.data(),
                             opt_workspace_ptr<int32_t>(W), common);
        },
        nb::arg("scale"), nb::arg("n"), nb::arg("Ap"), nb::arg("Ai"),
        nb::arg("Ax"), nb::arg("Rs"), nb::arg("W") = nb::none(),
        nb::arg("common"));

  m.def("z_scale",
        [](int32_t scale, int32_t n, nb::ndarray<int32_t> Ap,
           nb::ndarray<int32_t> Ai, nb::ndarray<std::complex<double>> Ax,
           nb::ndarray<double> Rs, const nb::object& W, klu_common* common) {
          return klu_z_scale(scale, n, Ap.data(), Ai.data(), complex_data_ptr(Ax),
                             Rs.data(), opt_workspace_ptr<int32_t>(W), common);
        },
        nb::arg("scale"), nb::arg("n"), nb::arg("Ap"), nb::arg("Ai"),
        nb::arg("Ax"), nb::arg("Rs"), nb::arg("W") = nb::none(),
        nb::arg("common"));

  m.def("l_scale",
        [](int scale, int64_t n, nb::ndarray<int64_t> Ap,
           nb::ndarray<int64_t> Ai, nb::ndarray<double> Ax,
           nb::ndarray<double> Rs, const nb::object& W, klu_l_common* common) {
          return klu_l_scale(scale, n, Ap.data(), Ai.data(), Ax.data(), Rs.data(),
                             opt_workspace_ptr<int64_t>(W), common);
        },
        nb::arg("scale"), nb::arg("n"), nb::arg("Ap"), nb::arg("Ai"),
        nb::arg("Ax"), nb::arg("Rs"), nb::arg("W") = nb::none(),
        nb::arg("common"));

  m.def("zl_scale",
        [](int scale, int64_t n, nb::ndarray<int64_t> Ap,
           nb::ndarray<int64_t> Ai, nb::ndarray<double> Ax,
           nb::ndarray<double> Rs, const nb::object& W, klu_l_common* common) {
          return klu_zl_scale(scale, n, Ap.data(), Ai.data(), Ax.data(),
                              Rs.data(), opt_workspace_ptr<int64_t>(W), common);
        },
        nb::arg("scale"), nb::arg("n"), nb::arg("Ap"), nb::arg("Ai"),
        nb::arg("Ax"), nb::arg("Rs"), nb::arg("W") = nb::none(),
        nb::arg("common"));

  m.def("zl_scale",
        [](int scale, int64_t n, nb::ndarray<int64_t> Ap,
           nb::ndarray<int64_t> Ai, nb::ndarray<std::complex<double>> Ax,
           nb::ndarray<double> Rs, const nb::object& W, klu_l_common* common) {
          return klu_zl_scale(scale, n, Ap.data(), Ai.data(), complex_data_ptr(Ax),
                              Rs.data(), opt_workspace_ptr<int64_t>(W), common);
        },
        nb::arg("scale"), nb::arg("n"), nb::arg("Ap"), nb::arg("Ai"),
        nb::arg("Ax"), nb::arg("Rs"), nb::arg("W") = nb::none(),
        nb::arg("common"));

  m.def(
      "extract",
      [](klu_numeric* numeric, klu_symbolic* symbolic, nb::ndarray<int32_t> Lp,
         nb::ndarray<int32_t> Li, nb::ndarray<double> Lx,
         nb::ndarray<int32_t> Up, nb::ndarray<int32_t> Ui,
         nb::ndarray<double> Ux, nb::ndarray<int32_t> Fp,
         nb::ndarray<int32_t> Fi, nb::ndarray<double> Fx,
         nb::ndarray<int32_t> P, nb::ndarray<int32_t> Q, nb::ndarray<double> Rs,
         nb::ndarray<int32_t> R, klu_common* common) {
        return klu_extract(numeric, symbolic, Lp.data(), Li.data(), Lx.data(),
                           Up.data(), Ui.data(), Ux.data(), Fp.data(), Fi.data(),
                           Fx.data(), P.data(), Q.data(), Rs.data(), R.data(),
                           common);
      },
      nb::arg("numeric"), nb::arg("symbolic"), nb::arg("Lp"), nb::arg("Li"),
      nb::arg("Lx"), nb::arg("Up"), nb::arg("Ui"), nb::arg("Ux"),
      nb::arg("Fp"), nb::arg("Fi"), nb::arg("Fx"), nb::arg("P"),
      nb::arg("Q"), nb::arg("Rs"), nb::arg("R"), nb::arg("common"),
      doc_klu_extract.c_str());

  m.def(
      "z_extract",
      [](klu_numeric* numeric, klu_symbolic* symbolic, nb::ndarray<int32_t> Lp,
         nb::ndarray<int32_t> Li, nb::ndarray<double> Lx,
         nb::ndarray<double> Lz, nb::ndarray<int32_t> Up,
         nb::ndarray<int32_t> Ui, nb::ndarray<double> Ux,
         nb::ndarray<double> Uz, nb::ndarray<int32_t> Fp,
         nb::ndarray<int32_t> Fi, nb::ndarray<double> Fx,
         nb::ndarray<double> Fz, nb::ndarray<int32_t> P, nb::ndarray<int32_t> Q,
         nb::ndarray<double> Rs, nb::ndarray<int32_t> R, klu_common* common) {
        return klu_z_extract(numeric, symbolic, Lp.data(), Li.data(), Lx.data(),
                             Lz.data(), Up.data(), Ui.data(), Ux.data(), Uz.data(),
                             Fp.data(), Fi.data(), Fx.data(), Fz.data(), P.data(),
                             Q.data(), Rs.data(), R.data(), common);
      },
      nb::arg("numeric"), nb::arg("symbolic"), nb::arg("Lp"), nb::arg("Li"),
      nb::arg("Lx"), nb::arg("Lz"), nb::arg("Up"), nb::arg("Ui"),
      nb::arg("Ux"), nb::arg("Uz"), nb::arg("Fp"), nb::arg("Fi"),
      nb::arg("Fx"), nb::arg("Fz"), nb::arg("P"), nb::arg("Q"),
      nb::arg("Rs"), nb::arg("R"), nb::arg("common"));

  m.def(
      "l_extract",
      [](klu_l_numeric* numeric, klu_l_symbolic* symbolic,
         nb::ndarray<int64_t> Lp, nb::ndarray<int64_t> Li,
         nb::ndarray<double> Lx, nb::ndarray<int64_t> Up,
         nb::ndarray<int64_t> Ui, nb::ndarray<double> Ux,
         nb::ndarray<int64_t> Fp, nb::ndarray<int64_t> Fi,
         nb::ndarray<double> Fx, nb::ndarray<int64_t> P,
         nb::ndarray<int64_t> Q, nb::ndarray<double> Rs,
         nb::ndarray<int64_t> R, klu_l_common* common) {
        return klu_l_extract(numeric, symbolic, Lp.data(), Li.data(), Lx.data(),
                             Up.data(), Ui.data(), Ux.data(), Fp.data(), Fi.data(),
                             Fx.data(), P.data(), Q.data(), Rs.data(), R.data(),
                             common);
      },
      nb::arg("numeric"), nb::arg("symbolic"), nb::arg("Lp"), nb::arg("Li"),
      nb::arg("Lx"), nb::arg("Up"), nb::arg("Ui"), nb::arg("Ux"),
      nb::arg("Fp"), nb::arg("Fi"), nb::arg("Fx"), nb::arg("P"),
      nb::arg("Q"), nb::arg("Rs"), nb::arg("R"), nb::arg("common"));

  m.def(
      "zl_extract",
      [](klu_l_numeric* numeric, klu_l_symbolic* symbolic,
         nb::ndarray<int64_t> Lp, nb::ndarray<int64_t> Li,
         nb::ndarray<double> Lx, nb::ndarray<double> Lz,
         nb::ndarray<int64_t> Up, nb::ndarray<int64_t> Ui,
         nb::ndarray<double> Ux, nb::ndarray<double> Uz,
         nb::ndarray<int64_t> Fp, nb::ndarray<int64_t> Fi,
         nb::ndarray<double> Fx, nb::ndarray<double> Fz,
         nb::ndarray<int64_t> P, nb::ndarray<int64_t> Q,
         nb::ndarray<double> Rs, nb::ndarray<int64_t> R,
         klu_l_common* common) {
        return klu_zl_extract(numeric, symbolic, Lp.data(), Li.data(), Lx.data(),
                              Lz.data(), Up.data(), Ui.data(), Ux.data(), Uz.data(),
                              Fp.data(), Fi.data(), Fx.data(), Fz.data(), P.data(),
                              Q.data(), Rs.data(), R.data(), common);
      },
      nb::arg("numeric"), nb::arg("symbolic"), nb::arg("Lp"), nb::arg("Li"),
      nb::arg("Lx"), nb::arg("Lz"), nb::arg("Up"), nb::arg("Ui"),
      nb::arg("Ux"), nb::arg("Uz"), nb::arg("Fp"), nb::arg("Fi"),
      nb::arg("Fx"), nb::arg("Fz"), nb::arg("P"), nb::arg("Q"),
      nb::arg("Rs"), nb::arg("R"), nb::arg("common"));

  m.def("version", []() {
    int version[3] = {0, 0, 0};
    klu_version(version);
    return nb::make_tuple(version[0], version[1], version[2]);
  });
}

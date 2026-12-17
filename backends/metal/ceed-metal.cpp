// Copyright (c) 2017-2026, Lawrence Livermore National Security, LLC and other CEED contributors.
// All Rights Reserved. See the top-level LICENSE and NOTICE files for details.
//
// SPDX-License-Identifier: BSD-2-Clause
//
// This file is part of CEED:  http://github.com/ceed

// Metal backend (Apple GPUs).
//
// Every object except CeedOperator is delegated to /cpu/self/xsmm/blocked (or /cpu/self/opt/blocked without LIBXSMM; CEED_METAL_CPU overrides), so vectors, restrictions, bases and QFunctions live on the host
// exactly as they do on the CPU backend. CeedOperatorApplyAdd is replaced by a generated Metal kernel: one thread per element gathers the
// element's active input (with orientations), applies the basis, calls the user QFunction (compiled from its source as Metal Shading
// Language), applies the transpose basis and writes the element's contribution; a second kernel sums element contributions into the output
// L-vector through a precomputed transpose map (deterministic, no atomics).
//
// Apple GPUs have no fp64, so all GPU arithmetic is fp32: the active vectors, passive vectors, basis matrices and QFunction context are converted
// on the host. QFunction contexts are treated as arrays of 8-byte entries that are either an int32 or a double (Palace's CeedIntScalar union);
// the GPU sees each entry as {int32 low word, float(double)}.
//
// Anything the generator does not handle (operators at points, passive outputs, unknown restriction types, contexts that are not 8-byte
// entries, compile failures) runs on the CPU fallback operator. Assembly (diagonal, full) always runs on the CPU fallback.
//
// Environment:
//   CEED_METAL_CHECK=n    compare the first n applies of each operator against the CPU fallback and print the relative error
//   CEED_METAL_VERBOSE=1  print each generated kernel's configuration
//   CEED_METAL_DUMP=dir   write each generated kernel's source to dir
//   CEED_METAL_SETUP_ON_GPU=1  also run operators without an active input (setup: geometric factors, quadrature data) on the GPU;
//                         by default they stay on the CPU in fp64
//   CEED_METAL_CPU_FIRST=n  run the first n applies of each operator on the CPU in fp64 (default 1: one-shot setup operators never
//                         reach the GPU)

#include <ceed.h>
#include <ceed/backend.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace {

struct CeedMetal {
  id<MTLDevice>               device       = nil;
  id<MTLCommandQueue>         queue        = nil;
  id<MTLComputePipelineState> scatter      = nil;
  long                        check        = 0;
  int                         verbose      = 0;
  int                         setup_on_gpu = 0;
  int                         timing       = 0;
  long                        cpu_first    = 1;
  int                         tg = 64, unroll_q = 1, coop = 2;
  std::string                 dump;
};

struct RstrData {
  CeedRestrictionType type     = CEED_RESTRICTION_STANDARD;
  CeedInt             num_elem = 0, elem_size = 0, num_comp = 0, comp_stride = 0, strides[3] = {0, 0, 0};
  CeedSize            l_size  = 0;
  id<MTLBuffer>       offsets = nil, orients = nil;  // orients: uchar per node (oriented) or char triple per node (curl-oriented)
  int                 offsets_slot = -1, orients_slot = -1;
};

struct Field {
  bool         active    = false;
  CeedEvalMode eval_mode = CEED_EVAL_NONE;
  CeedInt      num_comp = 1, P = 0, q_comp = 1, size = 0;
  int          rstr     = -1;  // index into MetalOp::rstrs
  CeedSize     B_offset = -1;  // into the B buffer (floats): basis matrix, or weights for CEED_EVAL_WEIGHT
  int          lvec     = -1;  // passive input: index into MetalOp::passive
  // Active output
  id<MTLBuffer> e_buf = nil, row_ptr = nil, col_idx = nil;
  int           e_slot = -1;
  CeedSize      n_rows = 0;
};

struct Passive {
  bool          transposed = false;  // strided E-layout data stored as [(node * num_comp + comp) * num_elem + elem]
  CeedInt       t_P = 0, t_nc = 0, t_ne = 0, t_strides[3] = {0, 0, 0};
  CeedVector    vec   = NULL;
  uint64_t      state = ~0ull;
  CeedSize      len   = 0;
  id<MTLBuffer> buf   = nil;
  int           slot  = -1;
};

struct MetalOp {
  bool                        built = false, use_fallback = false;
  CeedInt                     num_elem = 0, Q = 0;
  std::vector<Field>          in, out;
  std::vector<RstrData>       rstrs;
  std::vector<Passive>        passive;
  id<MTLBuffer>               B = nil, ctx = nil, l_in = nil, l_out = nil;
  int                         B_slot = -1, ctx_slot = -1, l_in_slot = -1;
  uint64_t                    ctx_state   = ~0ull;
  size_t                      ctx_entries = 0;
  bool                        ctx_raw     = false;  // context copied byte for byte as 4-byte words (no CeedScalar fields)
  CeedSize                    l_in_len = 0, l_out_len = 0;
  id<MTLComputePipelineState> pso    = nil;
  int                         coop_E = 0, coop_S = 0;
  id<MTLComputePipelineState> v_pso[2] = {nil, nil};
  int                         v_E[2] = {0, 0}, v_tries[2] = {0, 0}, chosen = -1;
  double                      v_time[2] = {0, 0};  // cooperative kernel: elements and slots (threads per element) per threadgroup
  long                        applies = 0, cpu_applies = 0;
  double                      t_gpu = 0, t_host = 0, t_gpu_elem = 0, t_in = 0, t_sub = 0, t_out = 0;
  std::string                 name;
};

const char *kScatterSource = R"(
#include <metal_stdlib>
using namespace metal;
kernel void ceed_metal_scatter(device const float *e [[buffer(0)]], device const int *row_ptr [[buffer(1)]], device const int *col_idx [[buffer(2)]],
                               device float *l [[buffer(3)]], constant uint &n [[buffer(4)]], uint i [[thread_position_in_grid]]) {
  if (i >= n) return;
  float s = 0.0f;
  for (int k = row_ptr[i]; k < row_ptr[i + 1]; k++) s += e[col_idx[k]];
  l[i] += s;
}
)";

// Prelude for user QFunction source compiled as Metal Shading Language
const char *kPrelude = R"(#include <metal_stdlib>
using namespace metal;
#define CEED_RUNNING_JIT_PASS 1
#define CEED_QFUNCTION_DEFS_H 1
typedef float CeedScalar;
typedef int   CeedInt;
typedef char  CeedInt8;
typedef long  CeedSize;
#define CEED_SCALAR_IS_FP32
#define CEED_EPSILON 6e-08
#define CEED_QFUNCTION(name) static inline int name
#define CEED_QFUNCTION_HELPER static inline
#define CEED_QFUNCTION_HELPER_ATTR
#define CEED_QFUNCTION_ATTR
#define CeedPragmaSIMD
#define CEED_Q_VLA 1
#define CEED_ERROR_SUCCESS 0
#define CeedIntMin(a, b) ((a) < (b) ? (a) : (b))
#define CeedIntMax(a, b) ((a) > (b) ? (a) : (b))
)";

int CeedMetalError(Ceed ceed, const std::string &msg) { return CeedError(ceed, CEED_ERROR_BACKEND, "%s", msg.c_str()); }

// Inline quoted includes; drop system and libCEED includes (the prelude provides those definitions)
bool LoadSource(const std::string &path, std::set<std::string> &seen, std::ostringstream &out, std::string &err) {
  char real[PATH_MAX];
  if (!realpath(path.c_str(), real)) {
    err = "cannot resolve QFunction source " + path;
    return false;
  }
  std::string key(real);
  if (seen.count(key)) return true;
  seen.insert(key);
  std::ifstream f(key);
  if (!f) {
    err = "cannot read QFunction source " + key;
    return false;
  }
  const std::string dir = key.substr(0, key.find_last_of('/') + 1);
  std::string       line;
  out << "// ---- " << key << "\n";
  while (std::getline(f, line)) {
    size_t p = line.find_first_not_of(" \t");
    if (p != std::string::npos && line.compare(p, 8, "#include") == 0) {
      size_t q1 = line.find('"', p);
      if (q1 != std::string::npos) {
        size_t      q2  = line.find('"', q1 + 1);
        std::string inc = line.substr(q1 + 1, q2 - q1 - 1);
        if (!LoadSource(inc[0] == '/' ? inc : dir + inc, seen, out, err)) return false;
      } else {
        out << "// (dropped) " << line << "\n";
      }
      continue;
    }
    if (p != std::string::npos && line.compare(p, 12, "#pragma once") == 0) continue;
    out << line << "\n";
  }
  return true;
}

id<MTLBuffer> NewBuffer(CeedMetal *m, size_t bytes) {
  return [m->device newBufferWithLength:std::max<size_t>(bytes, 16) options:MTLResourceStorageModeShared];
}

id<MTLBuffer> NewBufferWith(CeedMetal *m, const void *data, size_t bytes) {
  if (!bytes) return NewBuffer(m, 16);
  return [m->device newBufferWithBytes:data length:bytes options:MTLResourceStorageModeShared];
}

void ToFloat(const CeedScalar *src, float *dst, CeedSize n) {
  for (CeedSize i = 0; i < n; i++) dst[i] = (float)src[i];
}

#ifdef CEED_SCALAR_IS_FP32
// Single precision build: CeedScalar is float on both sides, so the context is uploaded byte for byte as 4-byte words.
constexpr size_t kCtxEntryBytes = 4;
#else
// Double precision build: QFunction context as {int32 low word, float(double)} per 8-byte entry
constexpr size_t kCtxEntryBytes = 8;
#endif

int UploadContext(Ceed ceed, CeedMetal *m, CeedQFunction qf, MetalOp *impl, bool *ok) {
  CeedQFunctionContext ctx = NULL;

  *ok = true;
  CeedCallBackend(CeedQFunctionGetInnerContext(qf, &ctx));
  if (!ctx) {
    impl->ctx_entries = 0;
    return CEED_ERROR_SUCCESS;
  }
  uint64_t state;
  size_t   size;

  CeedCallBackend(CeedQFunctionContextGetState(ctx, &state));
  CeedCallBackend(CeedQFunctionContextGetContextSize(ctx, &size));
  const size_t entry_bytes = impl->ctx_raw ? 4 : kCtxEntryBytes;

  if (size % entry_bytes || size / entry_bytes > 2048) {
    *ok = false;
    return CEED_ERROR_SUCCESS;
  }
  if (impl->ctx && state == impl->ctx_state) return CEED_ERROR_SUCCESS;
  const char *data;

  CeedCallBackend(CeedQFunctionContextGetDataRead(ctx, CEED_MEM_HOST, &data));
  impl->ctx_entries = size / entry_bytes;
  if (!impl->ctx) impl->ctx = NewBuffer(m, size);
#ifdef CEED_SCALAR_IS_FP32
  memcpy(impl->ctx.contents, data, size);
#else
  if (impl->ctx_raw) {
    memcpy(impl->ctx.contents, data, size);
    CeedCallBackend(CeedQFunctionContextRestoreDataRead(ctx, &data));
    impl->ctx_state = state;
    return CEED_ERROR_SUCCESS;
  }
  struct Entry {
    int32_t first;
    float   second;
  } *e = (Entry *)impl->ctx.contents;
  for (size_t i = 0; i < impl->ctx_entries; i++) {
    int32_t lo;
    double  d;

    memcpy(&lo, data + 8 * i, 4);
    memcpy(&d, data + 8 * i, 8);
    e[i].first  = lo;
    e[i].second = (float)d;
  }
#endif
  CeedCallBackend(CeedQFunctionContextRestoreDataRead(ctx, &data));
  impl->ctx_state = state;
  return CEED_ERROR_SUCCESS;
}

// Restriction data, shared by fields that use the same CeedElemRestriction
int AddRestriction(Ceed ceed, CeedMetal *m, MetalOp *impl, std::map<CeedElemRestriction, int> &known, CeedElemRestriction rstr, int *index,
                   bool *ok) {
  *ok     = true;
  auto it = known.find(rstr);
  if (it != known.end()) {
    *index = it->second;
    return CEED_ERROR_SUCCESS;
  }
  RstrData r;
  bool     is_points;

  CeedCallBackend(CeedElemRestrictionIsAtPoints(rstr, &is_points));
  if (is_points) {
    *ok = false;
    return CEED_ERROR_SUCCESS;
  }
  CeedCallBackend(CeedElemRestrictionGetType(rstr, &r.type));
  CeedCallBackend(CeedElemRestrictionGetNumElements(rstr, &r.num_elem));
  CeedCallBackend(CeedElemRestrictionGetElementSize(rstr, &r.elem_size));
  CeedCallBackend(CeedElemRestrictionGetNumComponents(rstr, &r.num_comp));
  CeedCallBackend(CeedElemRestrictionGetLVectorSize(rstr, &r.l_size));
  const CeedSize n = (CeedSize)r.num_elem * r.elem_size;

  switch (r.type) {
    case CEED_RESTRICTION_STRIDED: {
      bool backend_strides;

      CeedCallBackend(CeedElemRestrictionHasBackendStrides(rstr, &backend_strides));
      r.strides[0] = 1;
      r.strides[1] = r.elem_size;
      r.strides[2] = r.elem_size * r.num_comp;
      if (!backend_strides) CeedCallBackend(CeedElemRestrictionGetStrides(rstr, r.strides));
    } break;
    case CEED_RESTRICTION_STANDARD:
    case CEED_RESTRICTION_ORIENTED:
    case CEED_RESTRICTION_CURL_ORIENTED: {
      const CeedInt *offsets;

      CeedCallBackend(CeedElemRestrictionGetCompStride(rstr, &r.comp_stride));
      CeedCallBackend(CeedElemRestrictionGetOffsets(rstr, CEED_MEM_HOST, &offsets));
      {
        // Element-fastest layout so that neighboring threads (elements) read neighboring words
        std::vector<int32_t> t(n);
        for (CeedInt e = 0; e < r.num_elem; e++)
          for (CeedInt k = 0; k < r.elem_size; k++) t[(CeedSize)k * r.num_elem + e] = offsets[(CeedSize)e * r.elem_size + k];
        r.offsets = NewBufferWith(m, t.data(), n * sizeof(int32_t));
      }
      CeedCallBackend(CeedElemRestrictionRestoreOffsets(rstr, &offsets));
      if (r.type == CEED_RESTRICTION_ORIENTED) {
        const bool          *orients;
        std::vector<uint8_t> o(n);

        CeedCallBackend(CeedElemRestrictionGetOrientations(rstr, CEED_MEM_HOST, &orients));
        for (CeedInt e = 0; e < r.num_elem; e++)
          for (CeedInt k = 0; k < r.elem_size; k++) o[(CeedSize)k * r.num_elem + e] = orients[(CeedSize)e * r.elem_size + k] ? 1 : 0;
        CeedCallBackend(CeedElemRestrictionRestoreOrientations(rstr, &orients));
        r.orients = NewBufferWith(m, o.data(), n);
      } else if (r.type == CEED_RESTRICTION_CURL_ORIENTED) {
        const CeedInt8 *curl_orients;

        CeedCallBackend(CeedElemRestrictionGetCurlOrientations(rstr, CEED_MEM_HOST, &curl_orients));
        std::vector<int8_t> t(3 * n);
        for (CeedInt e = 0; e < r.num_elem; e++)
          for (CeedInt k = 0; k < 3 * r.elem_size; k++) t[(CeedSize)k * r.num_elem + e] = curl_orients[(CeedSize)e * 3 * r.elem_size + k];
        r.orients = NewBufferWith(m, t.data(), 3 * n);
        CeedCallBackend(CeedElemRestrictionRestoreCurlOrientations(rstr, &curl_orients));
      }
    } break;
    default:
      *ok = false;
      return CEED_ERROR_SUCCESS;
  }
  impl->rstrs.push_back(r);
  *index      = (int)impl->rstrs.size() - 1;
  known[rstr] = *index;
  return CEED_ERROR_SUCCESS;
}

// Expression for the L-vector index of element node `node_expr`, component `comp`
std::string LIndex(const RstrData &r, int ri, const std::string &node_expr, int comp, bool transposed = false) {
  std::ostringstream s;

  if (transposed) {
    s << "(((" << node_expr << ") * " << r.num_comp << " + " << comp << ") * " << r.num_elem << " + e)";
  } else if (r.type == CEED_RESTRICTION_STRIDED) {
    s << "((" << node_expr << ") * " << r.strides[0] << " + " << comp * r.strides[1] << " + e * " << r.strides[2] << ")";
  } else {
    s << "(r" << ri << "_off[(" << node_expr << ") * " << r.num_elem << " + e] + " << comp * r.comp_stride << ")";
  }
  return s.str();
}

int BuildKernel(CeedOperator op, MetalOp *impl) {
  Ceed       ceed;
  CeedMetal *m;

  CeedCallBackend(CeedOperatorGetCeed(op, &ceed));
  CeedCallBackend(CeedGetData(ceed, &m));
  impl->built   = true;
  auto fallback = [&](const std::string &why) {
    impl->use_fallback = true;
    if (m->verbose) fprintf(stderr, "[ceed-metal] operator %s on CPU: %s\n", impl->name.c_str(), why.c_str());
    return CEED_ERROR_SUCCESS;
  };

  bool is_at_points;

  CeedCallBackend(CeedOperatorIsAtPoints(op, &is_at_points));
  if (is_at_points) return fallback("operator at points");

  CeedQFunction       qf;
  CeedInt             num_in, num_out, qf_num_in, qf_num_out;
  CeedOperatorField  *op_in, *op_out;
  CeedQFunctionField *qf_in, *qf_out;
  const char         *source_path = NULL, *kernel_name = NULL;

  CeedCallBackend(CeedOperatorGetQFunction(op, &qf));
  CeedCallBackend(CeedOperatorGetFields(op, &num_in, &op_in, &num_out, &op_out));
  CeedCallBackend(CeedQFunctionGetFields(qf, &qf_num_in, &qf_in, &qf_num_out, &qf_out));
  CeedCallBackend(CeedQFunctionGetSourcePath(qf, &source_path));
  CeedCallBackend(CeedQFunctionGetKernelName(qf, &kernel_name));
  CeedCallBackend(CeedOperatorGetNumElements(op, &impl->num_elem));
  CeedCallBackend(CeedOperatorGetNumQuadraturePoints(op, &impl->Q));
  impl->name = kernel_name ? kernel_name : "?";
  if (!source_path || !kernel_name || !kernel_name[0]) {
    CeedCallBackend(CeedQFunctionDestroy(&qf));
    return fallback("QFunction has no source");
  }

  std::map<CeedElemRestriction, int>            rstr_index;
  std::map<CeedVector, int>                     passive_index;
  std::map<std::pair<CeedBasis, int>, CeedSize> B_index;
  std::vector<float>                            B;
  std::string                                   why;
  const CeedInt                                 Q = impl->Q;

  auto field = [&](CeedOperatorField opf, CeedQFunctionField qff, bool is_input, Field &f) -> int {
    CeedElemRestriction rstr  = NULL;
    CeedBasis           basis = NULL;
    CeedVector          vec   = NULL;

    CeedCallBackend(CeedOperatorFieldGetElemRestriction(opf, &rstr));
    CeedCallBackend(CeedOperatorFieldGetBasis(opf, &basis));
    CeedCallBackend(CeedOperatorFieldGetVector(opf, &vec));
    CeedCallBackend(CeedQFunctionFieldGetEvalMode(qff, &f.eval_mode));
    CeedCallBackend(CeedQFunctionFieldGetSize(qff, &f.size));
    f.active = (vec == CEED_VECTOR_ACTIVE);
    if (!is_input && !f.active) why = "passive output";
    if (!is_input && f.eval_mode == CEED_EVAL_WEIGHT) why = "weight output";
    if (is_input && !f.active && vec != CEED_VECTOR_NONE) {
      auto it = passive_index.find(vec);
      if (it == passive_index.end()) {
        Passive p;
        CeedCallBackend(CeedVectorReferenceCopy(vec, &p.vec));
        impl->passive.push_back(p);
        f.lvec             = (int)impl->passive.size() - 1;
        passive_index[vec] = f.lvec;
      } else {
        f.lvec = it->second;
      }
    }
    if (f.eval_mode == CEED_EVAL_WEIGHT) {
      CeedInt    Qb;
      CeedVector w;

      CeedCallBackend(CeedBasisGetNumQuadraturePoints(basis, &Qb));
      if (Qb != Q)
        why = "weight basis Q mismatch";
      else {
        auto key = std::make_pair(basis, (int)CEED_EVAL_WEIGHT);
        auto it  = B_index.find(key);
        if (it == B_index.end()) {
          const CeedScalar *wa;

          CeedCallBackend(CeedVectorCreate(ceed, Q, &w));
          CeedCallBackend(CeedBasisApply(basis, 1, CEED_NOTRANSPOSE, CEED_EVAL_WEIGHT, CEED_VECTOR_NONE, w));
          CeedCallBackend(CeedVectorGetArrayRead(w, CEED_MEM_HOST, &wa));
          f.B_offset = (CeedSize)B.size();
          for (CeedInt q = 0; q < Q; q++) B.push_back((float)wa[q]);
          CeedCallBackend(CeedVectorRestoreArrayRead(w, &wa));
          CeedCallBackend(CeedVectorDestroy(&w));
          B_index[key] = f.B_offset;
        } else {
          f.B_offset = it->second;
        }
      }
    } else {
      bool ok;

      if (rstr == CEED_ELEMRESTRICTION_NONE || !rstr)
        why = "field without restriction";
      else {
        CeedCallBackend(AddRestriction(ceed, m, impl, rstr_index, rstr, &f.rstr, &ok));
        if (!ok)
          why = "unsupported restriction";
        else if (impl->rstrs[f.rstr].num_elem != impl->num_elem)
          why = "restriction element count mismatch";
      }
      if (why.empty()) {
        const RstrData &r = impl->rstrs[f.rstr];

        f.num_comp = r.num_comp;
        if (f.eval_mode == CEED_EVAL_NONE) {
          f.P      = r.elem_size;
          f.q_comp = 1;
          if (f.P != Q) why = "EVAL_NONE field with elem_size != Q";
          if (f.size != f.num_comp) why = "EVAL_NONE size mismatch";
        } else {
          CeedInt           Qb, ncb;
          const CeedScalar *mat = NULL;

          CeedCallBackend(CeedBasisGetNumNodes(basis, &f.P));
          CeedCallBackend(CeedBasisGetNumQuadraturePoints(basis, &Qb));
          CeedCallBackend(CeedBasisGetNumComponents(basis, &ncb));
          CeedCallBackend(CeedBasisGetNumQuadratureComponents(basis, f.eval_mode, &f.q_comp));
          if (Qb != Q) why = "basis Q mismatch";
          if (ncb != f.num_comp) why = "basis/restriction component mismatch";
          if (f.P != r.elem_size) why = "basis/restriction size mismatch";
          if (f.size != f.num_comp * f.q_comp) why = "QFunction field size mismatch";
          if (why.empty()) {
            auto key = std::make_pair(basis, (int)f.eval_mode);
            auto it  = B_index.find(key);
            if (it != B_index.end()) {
              f.B_offset = it->second;
            } else {
              switch (f.eval_mode) {
                case CEED_EVAL_INTERP:
                  CeedCallBackend(CeedBasisGetInterp(basis, &mat));
                  break;
                case CEED_EVAL_GRAD:
                  CeedCallBackend(CeedBasisGetGrad(basis, &mat));
                  break;
                case CEED_EVAL_DIV:
                  CeedCallBackend(CeedBasisGetDiv(basis, &mat));
                  break;
                case CEED_EVAL_CURL:
                  CeedCallBackend(CeedBasisGetCurl(basis, &mat));
                  break;
                default:
                  why = "unsupported eval mode";
              }
              if (mat) {
                f.B_offset = (CeedSize)B.size();
                for (CeedSize k = 0; k < (CeedSize)f.P * Q * f.q_comp; k++) B.push_back((float)mat[k]);
                B_index[key] = f.B_offset;
              }
            }
          }
        }
      }
    }
    CeedCallBackend(CeedVectorDestroy(&vec));
    CeedCallBackend(CeedElemRestrictionDestroy(&rstr));
    CeedCallBackend(CeedBasisDestroy(&basis));
    return CEED_ERROR_SUCCESS;
  };

  impl->in.resize(num_in);
  impl->out.resize(num_out);
  for (CeedInt i = 0; i < num_in && why.empty(); i++) CeedCallBackend(field(op_in[i], qf_in[i], true, impl->in[i]));
  for (CeedInt i = 0; i < num_out && why.empty(); i++) CeedCallBackend(field(op_out[i], qf_out[i], false, impl->out[i]));
  if (why.empty() && !m->setup_on_gpu) {
    // Operators without an active input compute setup data (geometric factors, quadrature data) once; keep them in fp64 on the CPU so the
    // only fp32 rounding is in the operators applied during the solve
    bool has_active_in = false;

    for (auto &f : impl->in) has_active_in |= f.active;
    if (!has_active_in) why = "setup operator (no active input), kept in fp64";
  }
#ifndef CEED_SCALAR_IS_FP32
  if (why.empty()) {
    // In a double precision build the GPU sees CeedScalar as float, so a context struct only keeps its layout if every 8-byte entry is
    // a CeedIntScalar-style union of an int32 and a double (Palace's convention); any other context goes to the CPU.
    CeedQFunctionContext ctx = NULL;

    CeedCallBackend(CeedQFunctionGetInnerContext(qf, &ctx));
    if (ctx) {
      std::ostringstream    src;
      std::set<std::string> seen_pre;
      std::string           err_pre;

      if (!LoadSource(source_path, seen_pre, src, err_pre) || src.str().find("union") == std::string::npos) {
        // Otherwise the context keeps its layout if its registered fields cover it and none of them is floating point in double
        const CeedContextFieldLabel *labels;
        CeedInt                      num_labels;
        size_t                       size, covered = 0;
        bool                         all_fixed = true;

        CeedCallBackend(CeedQFunctionContextGetContextSize(ctx, &size));
        CeedCallBackend(CeedQFunctionContextGetAllFieldLabels(ctx, &labels, &num_labels));
        for (CeedInt i = 0; i < num_labels; i++) {
          const char          *name, *desc;
          size_t               offset, num_values;
          CeedContextFieldType type;

          CeedCallBackend(CeedContextFieldLabelGetDescription(labels[i], &name, &offset, &num_values, &desc, &type));
          switch (type) {
            case CEED_CONTEXT_FIELD_BOOL:
            case CEED_CONTEXT_FIELD_BYTE:
            case CEED_CONTEXT_FIELD_INT8:
              covered += num_values;
              break;
            case CEED_CONTEXT_FIELD_INT:
            case CEED_CONTEXT_FIELD_INT32:
            case CEED_CONTEXT_FIELD_FLOAT:
              covered += 4 * num_values;
              break;
            default:
              all_fixed = false;
          }
        }
        if (all_fixed && covered == size && size % 4 == 0)
          impl->ctx_raw = true;
        else
          why = "QFunction context layout differs between host (double) and GPU (float)";
      }
    }
  }
#endif
  if (why.empty()) {
    bool ok;

    CeedCallBackend(UploadContext(ceed, m, qf, impl, &ok));
    if (!ok) why = "QFunction context is not an array of int32/double union entries";
  }
  if (!why.empty()) {
    CeedCallBackend(CeedQFunctionDestroy(&qf));
    return fallback(why);
  }

  // Passive vectors read only through one strided restriction are stored element-fastest
  for (size_t pi = 0; pi < impl->passive.size(); pi++) {
    int  rstr = -1;
    bool ok   = true;

    for (auto &f : impl->in) {
      if (f.active || f.lvec != (int)pi) continue;
      if (rstr == -1) rstr = f.rstr;
      ok &= (f.rstr == rstr && f.rstr >= 0 && impl->rstrs[f.rstr].type == CEED_RESTRICTION_STRIDED);
    }
    if (ok && rstr >= 0) {
      Passive        &p = impl->passive[pi];
      const RstrData &r = impl->rstrs[rstr];

      p.transposed = true;
      p.t_P        = r.elem_size;
      p.t_nc       = r.num_comp;
      p.t_ne       = r.num_elem;
      for (int k = 0; k < 3; k++) p.t_strides[k] = r.strides[k];
    }
  }
  auto transposed = [&](const Field &f) { return !f.active && f.lvec >= 0 && impl->passive[f.lvec].transposed; };

  // Buffer slots
  int  slot          = 0;
  bool has_active_in = false;
  for (auto &f : impl->in) has_active_in |= f.active;
  if (has_active_in) impl->l_in_slot = slot++;
  for (auto &p : impl->passive) p.slot = slot++;
  for (auto &r : impl->rstrs) {
    if (r.offsets) r.offsets_slot = slot++;
    if (r.orients) r.orients_slot = slot++;
  }
  impl->B      = NewBufferWith(m, B.data(), B.size() * sizeof(float));
  impl->B_slot = slot++;
  if (impl->ctx_entries) impl->ctx_slot = slot++;
  for (auto &f : impl->out) f.e_slot = slot++;
  if (slot > 31) {
    CeedCallBackend(CeedQFunctionDestroy(&qf));
    return fallback("too many buffers");
  }

  // Cooperative kernel: a threadgroup holds coop_E elements and coop_S threads per element (one per node or quadrature point);
  // element-local data lives in threadgroup memory, so each thread keeps only one point's values in registers.
  int  E_coop = 0, S = Q;
  long tg_floats_per_elem = 0;
  for (auto &f : impl->in) {
    if (f.eval_mode == CEED_EVAL_WEIGHT || f.eval_mode == CEED_EVAL_NONE) {
      if (f.eval_mode == CEED_EVAL_NONE && f.P != Q &&
          (impl->rstrs[f.rstr].type == CEED_RESTRICTION_ORIENTED || impl->rstrs[f.rstr].type == CEED_RESTRICTION_CURL_ORIENTED))
        S = -1;
    }
    if (f.eval_mode != CEED_EVAL_WEIGHT && S > 0) S = std::max<int>(S, f.P);
    if (f.eval_mode != CEED_EVAL_WEIGHT) tg_floats_per_elem += (long)f.num_comp * f.P;  // upper bound (shared gathers counted once later)
  }
  for (auto &f : impl->out) {
    if (S > 0) S = std::max<int>(S, f.P);
    if (f.eval_mode == CEED_EVAL_NONE && f.P != Q) S = -1;
    tg_floats_per_elem += (long)f.size * Q + (long)f.num_comp * f.P;
  }
  if (m->coop && S > 0) {
    E_coop = 32;
    while (E_coop > 1 && (E_coop * S > 1024 || E_coop * tg_floats_per_elem * 4 > 28 * 1024)) E_coop /= 2;
    if (E_coop * tg_floats_per_elem * 4 > 28 * 1024) E_coop = 0;
  }
  // Variant 0: one thread per element; variant 1: cooperative. With CEED_METAL_COOP=2 (default) both are built and the faster one
  // is picked from the GPU times of the first applies; 1 or 0 forces one.
  for (int variant = (m->coop == 1 && E_coop) ? 1 : 0; variant < ((m->coop && E_coop) ? 2 : 1); variant++)
    for (int E = variant ? E_coop : 0;; E = E / 2) {
      const bool coop = E > 0;
      // Generate kernel source
      std::ostringstream    code;
      std::set<std::string> seen;
      std::string           err;

#ifdef CEED_SCALAR_IS_FP32
      const bool union_ctx = false;
#else
      const bool union_ctx = !impl->ctx_raw;
#endif
      if (union_ctx)
        code << kPrelude << "struct CeedMetalCtxEntry { int first; float second; };\n#define union struct\n";
      else
        code << kPrelude << "struct CeedMetalCtxEntry { uint w; };\n";
      if (!LoadSource(source_path, seen, code, err)) {
        CeedCallBackend(CeedQFunctionDestroy(&qf));
        return fallback(err);
      }
      if (union_ctx) code << "#undef union\n";
      code << "\n";
      code << "kernel void ceed_metal_op(\n";
      {
        std::vector<std::string> args;
        if (impl->l_in_slot >= 0) args.push_back("device const float *l_in [[buffer(" + std::to_string(impl->l_in_slot) + ")]]");
        for (size_t i = 0; i < impl->passive.size(); i++)
          args.push_back("device const float *l_p" + std::to_string(i) + " [[buffer(" + std::to_string(impl->passive[i].slot) + ")]]");
        for (size_t i = 0; i < impl->rstrs.size(); i++) {
          const RstrData &r = impl->rstrs[i];
          if (r.offsets) args.push_back("device const int *r" + std::to_string(i) + "_off [[buffer(" + std::to_string(r.offsets_slot) + ")]]");
          if (r.orients)
            args.push_back(std::string("device const ") + (r.type == CEED_RESTRICTION_ORIENTED ? "uchar" : "char") + " *r" + std::to_string(i) +
                           "_or [[buffer(" + std::to_string(r.orients_slot) + ")]]");
        }
        args.push_back("constant float *B [[buffer(" + std::to_string(impl->B_slot) + ")]]");
        if (impl->ctx_slot >= 0) args.push_back("constant CeedMetalCtxEntry *ctx_g [[buffer(" + std::to_string(impl->ctx_slot) + ")]]");
        for (size_t i = 0; i < impl->out.size(); i++)
          args.push_back("device float *e_out" + std::to_string(i) + " [[buffer(" + std::to_string(impl->out[i].e_slot) + ")]]");
        if (coop) {
          args.push_back("uint tg_id [[threadgroup_position_in_grid]]");
          args.push_back("uint lid [[thread_index_in_threadgroup]]");
        } else {
          args.push_back("uint e [[thread_position_in_grid]]");
        }
        for (size_t i = 0; i < args.size(); i++) code << "    " << args[i] << (i + 1 < args.size() ? ",\n" : ") {\n");
      }
      if (coop) {
        const CeedInt NE        = impl->num_elem;
        auto          lvec_name = [&](const Field &f) { return f.active ? std::string("l_in") : "l_p" + std::to_string(f.lvec); };
        code << "  const uint el = lid % " << E << ", slot = lid / " << E << ";\n";
        code << "  const uint e = tg_id * " << E << " + el;\n";
        code << "  const bool valid = e < " << NE << ";\n";
        if (impl->ctx_slot >= 0) {
          code << "  CeedMetalCtxEntry ctx[" << impl->ctx_entries << "];\n";
          code << "  for (int k = 0; k < " << impl->ctx_entries << "; k++) ctx[k] = ctx_g[k];\n";
        }
        // Phase 1: gather (one thread per node)
        std::vector<std::string>                   u_name(impl->in.size());
        std::map<std::pair<int, std::string>, int> gathered_by;
        std::ostringstream                         ph1;
        for (size_t i = 0; i < impl->in.size(); i++) {
          const Field &f = impl->in[i];

          if (f.eval_mode == CEED_EVAL_WEIGHT) continue;
          const RstrData &r = impl->rstrs[f.rstr];
          if (f.eval_mode == CEED_EVAL_NONE && r.type != CEED_RESTRICTION_ORIENTED && r.type != CEED_RESTRICTION_CURL_ORIENTED) continue;
          const int  P   = f.P;
          const auto key = std::make_pair(f.rstr, lvec_name(f));

          if (gathered_by.count(key)) {
            u_name[i] = "u_s" + std::to_string(gathered_by[key]);
            continue;
          }
          gathered_by[key] = (int)i;
          u_name[i]        = "u_s" + std::to_string(i);
          code << "  threadgroup float u_s" << i << "[" << f.num_comp * P * E << "];\n";
          ph1 << "  if (valid && slot < " << P << ") {\n    const int n = slot;\n";
          for (int c = 0; c < f.num_comp; c++) {
            std::string dst = "u_s" + std::to_string(i) + "[(" + std::to_string(c * P) + " + n) * " + std::to_string(E) + " + el]";
            if (r.type == CEED_RESTRICTION_CURL_ORIENTED) {
              ph1 << "    {\n";
              ph1 << "      float v = " << lvec_name(f) << "[" << LIndex(r, f.rstr, "n", c) << "] * (float)r" << f.rstr << "_or[(3 * n + 1) * " << NE
                  << " + e];\n";
              ph1 << "      if (n > 0) v += " << lvec_name(f) << "[" << LIndex(r, f.rstr, "n - 1", c) << "] * (float)r" << f.rstr
                  << "_or[(3 * n + 0) * " << NE << " + e];\n";
              ph1 << "      if (n < " << P - 1 << ") v += " << lvec_name(f) << "[" << LIndex(r, f.rstr, "n + 1", c) << "] * (float)r" << f.rstr
                  << "_or[(3 * n + 2) * " << NE << " + e];\n";
              ph1 << "      " << dst << " = v;\n    }\n";
            } else if (r.type == CEED_RESTRICTION_ORIENTED) {
              ph1 << "    " << dst << " = (r" << f.rstr << "_or[n * " << NE << " + e] ? -1.0f : 1.0f) * " << lvec_name(f) << "["
                  << LIndex(r, f.rstr, "n", c) << "];\n";
            } else {
              ph1 << "    " << dst << " = " << lvec_name(f) << "[" << LIndex(r, f.rstr, "n", c, transposed(f)) << "];\n";
            }
          }
          ph1 << "  }\n";
        }
        for (size_t i = 0; i < impl->out.size(); i++) {
          const Field &f = impl->out[i];
          code << "  threadgroup float o_s" << i << "[" << f.size * Q * E << "];\n";
          code << "  threadgroup float v_s" << i << "[" << f.num_comp * f.P * E << "];\n";
        }
        code << ph1.str();
        code << "  threadgroup_barrier(mem_flags::mem_threadgroup);\n";
        // Phase 2: one thread per quadrature point
        code << "  if (valid && slot < " << Q << ") {\n    const int q = slot;\n";
        for (size_t i = 0; i < impl->in.size(); i++) {
          const Field &f = impl->in[i];

          code << "    float in" << i << "[" << f.size << "];\n";
          switch (f.eval_mode) {
            case CEED_EVAL_WEIGHT:
              code << "    in" << i << "[0] = B[" << f.B_offset << " + q];\n";
              break;
            case CEED_EVAL_NONE: {
              const RstrData &r        = impl->rstrs[f.rstr];
              const bool      gathered = r.type == CEED_RESTRICTION_ORIENTED || r.type == CEED_RESTRICTION_CURL_ORIENTED;
              for (int c = 0; c < f.num_comp; c++) {
                if (gathered)
                  code << "    in" << i << "[" << c << "] = " << u_name[i] << "[(" << c * f.P << " + q) * " << E << " + el];\n";
                else
                  code << "    in" << i << "[" << c << "] = " << lvec_name(f) << "[" << LIndex(r, f.rstr, "q", c, transposed(f)) << "];\n";
              }
            } break;
            default: {
              const int P = f.P;
              code << "    for (int d = 0; d < " << f.q_comp << "; d++) {\n";
              code << "      constant float *Bq = B + " << f.B_offset << " + q * " << P << " + d * " << P * Q << ";\n";
              for (int c = 0; c < f.num_comp; c++) {
                code << "      { float s = 0.0f; for (int p = 0; p < " << P << "; p++) s += Bq[p] * " << u_name[i] << "[(" << c * P << " + p) * " << E
                     << " + el]; in" << i << "[d * " << f.num_comp << " + " << c << "] = s; }\n";
              }
              code << "    }\n";
            }
          }
        }
        for (size_t i = 0; i < impl->out.size(); i++) code << "    float out" << i << "[" << impl->out[i].size << "];\n";
        code << "    const CeedScalar *ins[" << std::max<size_t>(impl->in.size(), 1) << "] = {";
        for (size_t i = 0; i < impl->in.size(); i++) code << (i ? ", " : "") << "in" << i;
        code << "};\n";
        code << "    CeedScalar *outs[" << std::max<size_t>(impl->out.size(), 1) << "] = {";
        for (size_t i = 0; i < impl->out.size(); i++) code << (i ? ", " : "") << "out" << i;
        code << "};\n";
        code << "    " << kernel_name << "(" << (impl->ctx_slot >= 0 ? "(void *)ctx" : "(void *)0") << ", 1, ins, outs);\n";
        for (size_t i = 0; i < impl->out.size(); i++)
          code << "    for (int k = 0; k < " << impl->out[i].size << "; k++) o_s" << i << "[(k * " << Q << " + q) * " << E << " + el] = out" << i
               << "[k];\n";
        code << "  }\n";
        code << "  threadgroup_barrier(mem_flags::mem_threadgroup);\n";
        // Phase 3: transpose basis, one thread per node
        for (size_t i = 0; i < impl->out.size(); i++) {
          const Field &f = impl->out[i];
          const int    P = f.P;

          code << "  if (valid && slot < " << P << ") {\n    const int n = slot;\n";
          for (int c = 0; c < f.num_comp; c++) {
            if (f.eval_mode == CEED_EVAL_NONE) {
              code << "    v_s" << i << "[(" << c * P << " + n) * " << E << " + el] = o_s" << i << "[(" << c << " * " << Q << " + n) * " << E
                   << " + el];\n";
            } else {
              code << "    {\n      float s = 0.0f;\n";
              code << "      for (int d = 0; d < " << f.q_comp << "; d++) for (int q = 0; q < " << Q << "; q++)\n";
              code << "        s += B[" << f.B_offset << " + q * " << P << " + d * " << P * Q << " + n] * o_s" << i << "[((d * " << f.num_comp
                   << " + " << c << ") * " << Q << " + q) * " << E << " + el];\n";
              code << "      v_s" << i << "[(" << c * P << " + n) * " << E << " + el] = s;\n    }\n";
            }
          }
          code << "  }\n";
        }
        code << "  threadgroup_barrier(mem_flags::mem_threadgroup);\n";
        // Phase 4: transpose orientation and write element contributions (element-fastest)
        for (size_t i = 0; i < impl->out.size(); i++) {
          const Field    &f = impl->out[i];
          const RstrData &r = impl->rstrs[f.rstr];
          const int       P = f.P;
          auto            V = [&](const std::string &idx) {
            return "v_s" + std::to_string(i) + "[(c * " + std::to_string(P) + " + " + idx + ") * " + std::to_string(E) + " + el]";
          };

          code << "  if (valid && slot < " << P << ") for (int c = 0; c < " << f.num_comp << "; c++) {\n    const int n = slot;\n";
          if (r.type == CEED_RESTRICTION_CURL_ORIENTED) {
            code << "    float s = " << V("n") << " * (float)r" << f.rstr << "_or[(3 * n + 1) * " << NE << " + e];\n";
            code << "    if (n > 0) s += " << V("n - 1") << " * (float)r" << f.rstr << "_or[(3 * (n - 1) + 2) * " << NE << " + e];\n";
            code << "    if (n < " << P - 1 << ") s += " << V("n + 1") << " * (float)r" << f.rstr << "_or[(3 * (n + 1) + 0) * " << NE << " + e];\n";
          } else if (r.type == CEED_RESTRICTION_ORIENTED) {
            code << "    float s = (r" << f.rstr << "_or[n * " << NE << " + e] ? -1.0f : 1.0f) * " << V("n") << ";\n";
          } else {
            code << "    float s = " << V("n") << ";\n";
          }
          code << "    e_out" << i << "[(c * " << P << " + n) * " << NE << " + e] = s;\n";
          code << "  }\n";
        }
        code << "}\n";
      } else {
        code << "  if (e >= " << impl->num_elem << ") return;\n";
        if (impl->ctx_slot >= 0) {
          code << "  CeedMetalCtxEntry ctx[" << impl->ctx_entries << "];\n";
          code << "  for (int k = 0; k < " << impl->ctx_entries << "; k++) ctx[k] = ctx_g[k];\n";
        }

        auto lvec_name = [&](const Field &f) { return f.active ? std::string("l_in") : "l_p" + std::to_string(f.lvec); };

        // Gather element values of inputs that go through a basis (once per restriction and vector)
        std::vector<std::string>                   u_name(impl->in.size());
        std::map<std::pair<int, std::string>, int> gathered_by;
        for (size_t i = 0; i < impl->in.size(); i++) {
          const Field &f = impl->in[i];

          if (f.eval_mode == CEED_EVAL_WEIGHT) continue;
          const RstrData &r = impl->rstrs[f.rstr];
          if (f.eval_mode == CEED_EVAL_NONE && r.type != CEED_RESTRICTION_ORIENTED && r.type != CEED_RESTRICTION_CURL_ORIENTED) continue;
          const int     P   = f.P;
          const CeedInt NE  = impl->num_elem;
          const auto    key = std::make_pair(f.rstr, lvec_name(f));

          if (gathered_by.count(key)) {
            u_name[i] = "u" + std::to_string(gathered_by[key]);
            continue;
          }
          gathered_by[key] = (int)i;
          u_name[i]        = "u" + std::to_string(i);
          const bool tr    = transposed(f);
          code << "  float u" << i << "[" << f.num_comp * P << "];\n";
          code << "  for (int n = 0; n < " << P << "; n++) {\n";
          for (int c = 0; c < f.num_comp; c++) {
            if (r.type == CEED_RESTRICTION_CURL_ORIENTED) {
              code << "    {\n";
              code << "      float v = " << lvec_name(f) << "[" << LIndex(r, f.rstr, "n", c) << "] * (float)r" << f.rstr << "_or[(3 * n + 1) * " << NE
                   << " + e];\n";
              code << "      if (n > 0) v += " << lvec_name(f) << "[" << LIndex(r, f.rstr, "n - 1", c) << "] * (float)r" << f.rstr
                   << "_or[(3 * n + 0) * " << NE << " + e];\n";
              code << "      if (n < " << P - 1 << ") v += " << lvec_name(f) << "[" << LIndex(r, f.rstr, "n + 1", c) << "] * (float)r" << f.rstr
                   << "_or[(3 * n + 2) * " << NE << " + e];\n";
              code << "      u" << i << "[" << c * P << " + n] = v;\n";
              code << "    }\n";
            } else if (r.type == CEED_RESTRICTION_ORIENTED) {
              code << "    u" << i << "[" << c * P << " + n] = (r" << f.rstr << "_or[n * " << NE << " + e] ? -1.0f : 1.0f) * " << lvec_name(f) << "["
                   << LIndex(r, f.rstr, "n", c) << "];\n";
            } else {
              code << "    u" << i << "[" << c * P << " + n] = " << lvec_name(f) << "[" << LIndex(r, f.rstr, "n", c, tr) << "];\n";
            }
          }
          code << "  }\n";
        }
        for (size_t i = 0; i < impl->out.size(); i++) {
          const Field &f = impl->out[i];
          code << "  float v" << i << "[" << f.num_comp * f.P << "];\n";
          code << "  for (int k = 0; k < " << f.num_comp * f.P << "; k++) v" << i << "[k] = 0.0f;\n";
        }

        // Quadrature point loop
        if (m->unroll_q) code << "  #pragma unroll\n";
        code << "  for (int q = 0; q < " << Q << "; q++) {\n";
        for (size_t i = 0; i < impl->in.size(); i++) {
          const Field &f = impl->in[i];

          code << "    float in" << i << "[" << f.size << "];\n";
          switch (f.eval_mode) {
            case CEED_EVAL_WEIGHT:
              code << "    in" << i << "[0] = B[" << f.B_offset << " + q];\n";
              break;
            case CEED_EVAL_NONE: {
              const RstrData &r        = impl->rstrs[f.rstr];
              const bool      gathered = r.type == CEED_RESTRICTION_ORIENTED || r.type == CEED_RESTRICTION_CURL_ORIENTED;
              for (int c = 0; c < f.num_comp; c++) {
                if (gathered)
                  code << "    in" << i << "[" << c << "] = " << u_name[i] << "[" << c * f.P << " + q];\n";
                else
                  code << "    in" << i << "[" << c << "] = " << lvec_name(f) << "[" << LIndex(r, f.rstr, "q", c, transposed(f)) << "];\n";
              }
            } break;
            default: {
              const int P = f.P;
              code << "    for (int d = 0; d < " << f.q_comp << "; d++) {\n";
              code << "      constant float *Bq = B + " << f.B_offset << " + q * " << P << " + d * " << P * Q << ";\n";
              for (int c = 0; c < f.num_comp; c++) {
                code << "      { float s = 0.0f; for (int p = 0; p < " << P << "; p++) s += Bq[p] * " << u_name[i] << "[" << c * P << " + p]; in" << i
                     << "[d * " << f.num_comp << " + " << c << "] = s; }\n";
              }
              code << "    }\n";
            }
          }
        }
        for (size_t i = 0; i < impl->out.size(); i++) code << "    float out" << i << "[" << impl->out[i].size << "];\n";
        code << "    const CeedScalar *ins[" << std::max<size_t>(impl->in.size(), 1) << "] = {";
        for (size_t i = 0; i < impl->in.size(); i++) code << (i ? ", " : "") << "in" << i;
        code << "};\n";
        code << "    CeedScalar *outs[" << std::max<size_t>(impl->out.size(), 1) << "] = {";
        for (size_t i = 0; i < impl->out.size(); i++) code << (i ? ", " : "") << "out" << i;
        code << "};\n";
        code << "    " << kernel_name << "(" << (impl->ctx_slot >= 0 ? "(void *)ctx" : "(void *)0") << ", 1, ins, outs);\n";
        for (size_t i = 0; i < impl->out.size(); i++) {
          const Field &f = impl->out[i];
          if (f.eval_mode == CEED_EVAL_NONE) {
            for (int c = 0; c < f.num_comp; c++) code << "    v" << i << "[" << c * f.P << " + q] += out" << i << "[" << c << "];\n";
          } else {
            const int P = f.P;
            code << "    for (int d = 0; d < " << f.q_comp << "; d++) {\n";
            code << "      constant float *Bq = B + " << f.B_offset << " + q * " << P << " + d * " << P * Q << ";\n";
            for (int c = 0; c < f.num_comp; c++) {
              code << "      { const float o = out" << i << "[d * " << f.num_comp << " + " << c << "]; for (int p = 0; p < " << P << "; p++) v" << i
                   << "[" << c * P << " + p] += Bq[p] * o; }\n";
            }
            code << "    }\n";
          }
        }
        code << "  }\n";

        // Transpose orientation and write element contributions (element-fastest)
        for (size_t i = 0; i < impl->out.size(); i++) {
          const Field    &f  = impl->out[i];
          const RstrData &r  = impl->rstrs[f.rstr];
          const int       P  = f.P;
          const CeedInt   NE = impl->num_elem;

          code << "  for (int c = 0; c < " << f.num_comp << "; c++) for (int n = 0; n < " << P << "; n++) {\n";
          if (r.type == CEED_RESTRICTION_CURL_ORIENTED) {
            code << "    float s = v" << i << "[c * " << P << " + n] * (float)r" << f.rstr << "_or[(3 * n + 1) * " << NE << " + e];\n";
            code << "    if (n > 0) s += v" << i << "[c * " << P << " + n - 1] * (float)r" << f.rstr << "_or[(3 * (n - 1) + 2) * " << NE
                 << " + e];\n";
            code << "    if (n < " << P - 1 << ") s += v" << i << "[c * " << P << " + n + 1] * (float)r" << f.rstr << "_or[(3 * (n + 1) + 0) * " << NE
                 << " + e];\n";
          } else if (r.type == CEED_RESTRICTION_ORIENTED) {
            code << "    float s = (r" << f.rstr << "_or[n * " << NE << " + e] ? -1.0f : 1.0f) * v" << i << "[c * " << P << " + n];\n";
          } else {
            code << "    float s = v" << i << "[c * " << P << " + n];\n";
          }
          code << "    e_out" << i << "[(c * " << P << " + n) * " << NE << " + e] = s;\n";
          code << "  }\n";
        }
        code << "}\n";
      }
      if (!m->dump.empty()) {
        std::ofstream(m->dump + "/ceed_metal_" + impl->name + "_" + std::to_string((uintptr_t)op) + ".metal") << code.str();
      }

      // Compile
      {
        NSError           *error = nil;
        MTLCompileOptions *opts  = [MTLCompileOptions new];
        if (@available(macOS 15.0, *))
          opts.mathMode = MTLMathModeSafe;
        else
          opts.fastMathEnabled = NO;
        id<MTLLibrary> lib = [m->device newLibraryWithSource:@(code.str().c_str()) options:opts error:&error];
        if (!lib) {
          CeedCallBackend(CeedQFunctionDestroy(&qf));
          return fallback(std::string("compile failed: ") + (error ? error.localizedDescription.UTF8String : "?"));
        }
        id<MTLFunction> fn = [lib newFunctionWithName:@"ceed_metal_op"];
        impl->pso          = [m->device newComputePipelineStateWithFunction:fn error:&error];
        if (!impl->pso) {
          CeedCallBackend(CeedQFunctionDestroy(&qf));
          return fallback("pipeline creation failed");
        }
      }
      if (coop && impl->pso.maxTotalThreadsPerThreadgroup < (NSUInteger)(E * S)) {
        if (E > 1) continue;
        break;  // no cooperative variant
      }
      impl->v_pso[coop] = impl->pso;
      impl->v_E[coop]   = E;
      impl->coop_E      = E;
      impl->coop_S      = S;
      if (m->verbose) fprintf(stderr, "[ceed-metal] %s: %s kernel (E %d, S %d)\n", impl->name.c_str(), coop ? "cooperative" : "per-element", E, S);
      break;
    }

  // Element contribution buffers and transpose maps for the outputs
  for (auto &f : impl->out) {
    const RstrData      &r  = impl->rstrs[f.rstr];
    const CeedSize       NP = (CeedSize)f.num_comp * f.P, n_e = NP * impl->num_elem;
    const CeedInt       *offsets = NULL;
    std::vector<int32_t> l_of_e(n_e);

    if (r.type != CEED_RESTRICTION_STRIDED) offsets = (const int32_t *)r.offsets.contents;
    CeedSize max_l = 0;
    for (CeedInt e = 0; e < impl->num_elem; e++) {
      for (CeedInt c = 0; c < f.num_comp; c++) {
        for (CeedInt n = 0; n < f.P; n++) {
          CeedSize l = offsets ? (CeedSize)offsets[(CeedSize)n * impl->num_elem + e] + (CeedSize)c * r.comp_stride
                               : (CeedSize)n * r.strides[0] + (CeedSize)c * r.strides[1] + (CeedSize)e * r.strides[2];
          l_of_e[((CeedSize)c * f.P + n) * impl->num_elem + e] = (int32_t)l;
          max_l                                                = std::max(max_l, l + 1);
        }
      }
    }
    f.n_rows = max_l;
    std::vector<int32_t> row_ptr(max_l + 1, 0), col_idx(n_e);
    for (CeedSize k = 0; k < n_e; k++) row_ptr[l_of_e[k] + 1]++;
    for (CeedSize l = 0; l < max_l; l++) row_ptr[l + 1] += row_ptr[l];
    std::vector<int32_t> fill(row_ptr.begin(), row_ptr.end() - 1);
    for (CeedSize k = 0; k < n_e; k++) col_idx[fill[l_of_e[k]]++] = (int32_t)k;
    f.row_ptr = NewBufferWith(m, row_ptr.data(), row_ptr.size() * sizeof(int32_t));
    f.col_idx = NewBufferWith(m, col_idx.data(), col_idx.size() * sizeof(int32_t));
    f.e_buf   = NewBuffer(m, n_e * sizeof(float));
  }
  if (m->verbose) {
    fprintf(stderr, "[ceed-metal] operator %s on GPU: %d elements, Q=%d, %zu inputs, %zu outputs, %zu ctx entries\n", impl->name.c_str(),
            impl->num_elem, Q, impl->in.size(), impl->out.size(), impl->ctx_entries);
  }
  CeedCallBackend(CeedQFunctionDestroy(&qf));
  CeedCallBackend(CeedDestroy(&ceed));
  return CEED_ERROR_SUCCESS;
}

// Run the generated kernel; result (float) is left in impl->l_out
int RunKernel(CeedOperator op, MetalOp *impl, CeedMetal *m, CeedVector in_vec, CeedSize out_len) {
  Ceed          ceed;
  CeedQFunction qf;
  bool          ok;

  const double t_a = [NSDate timeIntervalSinceReferenceDate];

  CeedCallBackend(CeedOperatorGetCeed(op, &ceed));
  CeedCallBackend(CeedOperatorGetQFunction(op, &qf));
  CeedCallBackend(UploadContext(ceed, m, qf, impl, &ok));
  CeedCallBackend(CeedQFunctionDestroy(&qf));

  // Active input
  if (impl->l_in_slot >= 0) {
    CeedSize          len;
    const CeedScalar *a;

    CeedCallBackend(CeedVectorGetLength(in_vec, &len));
    if (!impl->l_in || impl->l_in_len < len) {
      impl->l_in     = NewBuffer(m, len * sizeof(float));
      impl->l_in_len = len;
    }
    CeedCallBackend(CeedVectorGetArrayRead(in_vec, CEED_MEM_HOST, &a));
    ToFloat(a, (float *)impl->l_in.contents, len);
    CeedCallBackend(CeedVectorRestoreArrayRead(in_vec, &a));
  }
  // Passive inputs (re-uploaded when they change)
  for (auto &p : impl->passive) {
    uint64_t state;

    CeedCallBackend(CeedVectorGetState(p.vec, &state));
    if (p.buf && state == p.state) continue;
    const CeedScalar *a;

    CeedCallBackend(CeedVectorGetLength(p.vec, &p.len));
    if (!p.buf) p.buf = NewBuffer(m, p.len * sizeof(float));
    CeedCallBackend(CeedVectorGetArrayRead(p.vec, CEED_MEM_HOST, &a));
    if (p.transposed) {
      float *t = (float *)p.buf.contents;
      for (CeedInt e = 0; e < p.t_ne; e++)
        for (CeedInt c = 0; c < p.t_nc; c++)
          for (CeedInt n = 0; n < p.t_P; n++)
            t[((CeedSize)n * p.t_nc + c) * p.t_ne + e] =
                (float)a[(CeedSize)n * p.t_strides[0] + (CeedSize)c * p.t_strides[1] + (CeedSize)e * p.t_strides[2]];
    } else {
      ToFloat(a, (float *)p.buf.contents, p.len);
    }
    CeedCallBackend(CeedVectorRestoreArrayRead(p.vec, &a));
    p.state = state;
  }
  // Output
  CeedSize rows = out_len;
  for (auto &f : impl->out) rows = std::max(rows, f.n_rows);
  if (!impl->l_out || impl->l_out_len < rows) {
    impl->l_out     = NewBuffer(m, rows * sizeof(float));
    impl->l_out_len = rows;
  }
  memset(impl->l_out.contents, 0, rows * sizeof(float));
  const double t_b = [NSDate timeIntervalSinceReferenceDate];
  impl->t_in += t_b - t_a;

  @autoreleasepool {
    id<MTLCommandBuffer>         cb  = [m->queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

    // Pick the kernel variant: try each a few times, then keep the faster
    int variant = impl->chosen;
    if (variant < 0) {
      if (!impl->v_pso[1])
        variant = impl->chosen = 0;
      else if (!impl->v_pso[0])
        variant = impl->chosen = 1;
      else if (impl->v_tries[0] < 3 || impl->v_tries[1] < 3)
        variant = impl->v_tries[0] <= impl->v_tries[1] ? 0 : 1;
      else {
        variant = impl->chosen = impl->v_time[1] < impl->v_time[0] ? 1 : 0;
        if (m->verbose)
          fprintf(stderr, "[ceed-metal] %s: picked %s kernel (%.3f vs %.3f ms)\n", impl->name.c_str(), variant ? "cooperative" : "per-element",
                  1e3 * impl->v_time[1] / 3, 1e3 * impl->v_time[0] / 3);
      }
    }
    impl->pso    = impl->v_pso[variant];
    impl->coop_E = impl->v_E[variant];
    [enc setComputePipelineState:impl->pso];
    if (impl->l_in_slot >= 0) [enc setBuffer:impl->l_in offset:0 atIndex:impl->l_in_slot];
    for (auto &p : impl->passive) [enc setBuffer:p.buf offset:0 atIndex:p.slot];
    for (auto &r : impl->rstrs) {
      if (r.offsets) [enc setBuffer:r.offsets offset:0 atIndex:r.offsets_slot];
      if (r.orients) [enc setBuffer:r.orients offset:0 atIndex:r.orients_slot];
    }
    [enc setBuffer:impl->B offset:0 atIndex:impl->B_slot];
    if (impl->ctx_slot >= 0) [enc setBuffer:impl->ctx offset:0 atIndex:impl->ctx_slot];
    for (auto &f : impl->out) [enc setBuffer:f.e_buf offset:0 atIndex:f.e_slot];
    {
      if (impl->coop_E) {
        NSUInteger n_tg = (impl->num_elem + impl->coop_E - 1) / impl->coop_E;
        [enc dispatchThreadgroups:MTLSizeMake(n_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(impl->coop_E * impl->coop_S, 1, 1)];
      } else {
        NSUInteger w = std::min<NSUInteger>(m->tg, impl->pso.maxTotalThreadsPerThreadgroup);
        [enc dispatchThreads:MTLSizeMake(impl->num_elem, 1, 1) threadsPerThreadgroup:MTLSizeMake(w, 1, 1)];
      }
    }
    if (m->timing > 1 || impl->chosen < 0) {
      // Separate command buffers so element kernel and sum are timed apart
      [enc endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      impl->t_gpu_elem += cb.GPUEndTime - cb.GPUStartTime;
      if (impl->chosen < 0) {
        impl->v_time[variant] += cb.GPUEndTime - cb.GPUStartTime;
        impl->v_tries[variant]++;
      }
      impl->t_gpu += cb.GPUEndTime - cb.GPUStartTime;
      cb  = [m->queue commandBuffer];
      enc = [cb computeCommandEncoder];
    }
    for (auto &f : impl->out) {
      uint32_t n = (uint32_t)f.n_rows;

      [enc setComputePipelineState:m->scatter];
      [enc setBuffer:f.e_buf offset:0 atIndex:0];
      [enc setBuffer:f.row_ptr offset:0 atIndex:1];
      [enc setBuffer:f.col_idx offset:0 atIndex:2];
      [enc setBuffer:impl->l_out offset:0 atIndex:3];
      [enc setBytes:&n length:sizeof(n) atIndex:4];
      NSUInteger w = std::min<NSUInteger>(256, m->scatter.maxTotalThreadsPerThreadgroup);
      [enc dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(w, 1, 1)];
    }
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    impl->t_gpu += cb.GPUEndTime - cb.GPUStartTime;
    impl->t_sub += [NSDate timeIntervalSinceReferenceDate] - t_b;
    if (cb.status != MTLCommandBufferStatusCompleted) {
      CeedCallBackend(CeedDestroy(&ceed));
      return CeedMetalError(ceed, "Metal command buffer failed");
    }
  }
  CeedCallBackend(CeedDestroy(&ceed));
  return CEED_ERROR_SUCCESS;
}

int CeedOperatorApplyAdd_Metal(CeedOperator op, CeedVector in_vec, CeedVector out_vec, CeedRequest *request) {
  Ceed       ceed;
  CeedMetal *m;
  MetalOp   *impl;

  CeedCallBackend(CeedOperatorGetCeed(op, &ceed));
  CeedCallBackend(CeedGetData(ceed, &m));
  CeedCallBackend(CeedOperatorGetData(op, &impl));
  if (!impl->built && impl->cpu_applies++ >= m->cpu_first) CeedCallBackend(BuildKernel(op, impl));
  if (!impl->built || impl->use_fallback || out_vec == CEED_VECTOR_NONE) {
    CeedOperator op_fallback;

    CeedCallBackend(CeedOperatorGetFallback(op, &op_fallback));
    CeedCallBackend(CeedOperatorApplyAdd(op_fallback, in_vec, out_vec, request));
    CeedCallBackend(CeedDestroy(&ceed));
    return CEED_ERROR_SUCCESS;
  }

  CeedSize out_len;

  CeedCallBackend(CeedVectorGetLength(out_vec, &out_len));
  const double t0 = [NSDate timeIntervalSinceReferenceDate];
  CeedCallBackend(RunKernel(op, impl, m, in_vec, out_len));
  impl->applies++;

  const float *g = (const float *)impl->l_out.contents;

  if (m->check && impl->applies <= m->check) {
    // Compare against the CPU fallback
    CeedOperator      op_fallback;
    CeedVector        ref;
    const CeedScalar *r;
    double            num = 0, den = 0, max_abs = 0;

    CeedCallBackend(CeedOperatorGetFallback(op, &op_fallback));
    CeedCallBackend(CeedVectorCreate(ceed, out_len, &ref));
    CeedCallBackend(CeedVectorSetValue(ref, 0.0));
    CeedCallBackend(CeedOperatorApplyAdd(op_fallback, in_vec, ref, CEED_REQUEST_IMMEDIATE));
    CeedCallBackend(CeedVectorGetArrayRead(ref, CEED_MEM_HOST, &r));
    for (CeedSize i = 0; i < out_len; i++) {
      const double d = (double)g[i] - r[i];

      num += d * d;
      den += r[i] * r[i];
      max_abs = std::max(max_abs, std::fabs(d));
    }
    if (m->verbose > 1 && num > 1e-6 * den) {
      int shown = 0;
      for (CeedSize i = 0; i < out_len && shown < 12; i++) {
        if (std::fabs((double)g[i] - r[i]) > 1e-4 * std::sqrt(den / out_len)) {
          fprintf(stderr, "[ceed-metal]   mismatch at %td: GPU %.6e CPU %.6e\n", i, (double)g[i], (double)r[i]);
          shown++;
        }
      }
    }
    CeedCallBackend(CeedVectorRestoreArrayRead(ref, &r));
    CeedCallBackend(CeedVectorDestroy(&ref));
    fprintf(stderr, "[ceed-metal] check %s apply %ld: rel l2 error %.3e (max abs %.3e, |ref| %.3e, n %td)\n", impl->name.c_str(), impl->applies,
            den > 0 ? std::sqrt(num / den) : std::sqrt(num), max_abs, std::sqrt(den), (ptrdiff_t)out_len);
  }

  CeedScalar *o;

  const double t_d = [NSDate timeIntervalSinceReferenceDate];
  CeedCallBackend(CeedVectorGetArray(out_vec, CEED_MEM_HOST, &o));
  for (CeedSize i = 0; i < out_len; i++) o[i] += g[i];
  CeedCallBackend(CeedVectorRestoreArray(out_vec, &o));
  impl->t_out += [NSDate timeIntervalSinceReferenceDate] - t_d;
  impl->t_host += [NSDate timeIntervalSinceReferenceDate] - t0;
  CeedCallBackend(CeedDestroy(&ceed));
  return CEED_ERROR_SUCCESS;
}

int CeedOperatorDestroy_Metal(CeedOperator op) {
  MetalOp *impl;

  CeedCallBackend(CeedOperatorGetData(op, &impl));
  {
    Ceed       ceed;
    CeedMetal *m;

    CeedCallBackend(CeedOperatorGetCeed(op, &ceed));
    CeedCallBackend(CeedGetData(ceed, &m));
    if (m->timing && impl->applies) {
      fprintf(stderr,
              "[ceed-metal] timing %s: %ld applies, %d elements, wall %.3f s, GPU %.3f s (%.3f ms/apply GPU, %.3f ms/apply element kernel, %.3f "
              "ms/apply wall)\n",
              impl->name.c_str(), impl->applies, impl->num_elem, impl->t_host, impl->t_gpu, 1e3 * impl->t_gpu / impl->applies,
              1e3 * impl->t_gpu_elem / impl->applies, 1e3 * impl->t_host / impl->applies);
      fprintf(stderr, "[ceed-metal] host %s: in %.3f s, submit+wait %.3f s, out %.3f s\n", impl->name.c_str(), impl->t_in, impl->t_sub, impl->t_out);
    }
    CeedCallBackend(CeedDestroy(&ceed));
  }
  for (auto &p : impl->passive) CeedCallBackend(CeedVectorDestroy(&p.vec));
  delete impl;
  return CEED_ERROR_SUCCESS;
}

int CeedOperatorCreate_Metal(CeedOperator op) {
  Ceed     ceed;
  MetalOp *impl = new MetalOp();

  CeedCallBackend(CeedOperatorGetCeed(op, &ceed));
  CeedCallBackend(CeedOperatorSetData(op, impl));
  CeedCallBackend(CeedSetBackendFunction(ceed, "Operator", op, "ApplyAdd", CeedOperatorApplyAdd_Metal));
  CeedCallBackend(CeedSetBackendFunction(ceed, "Operator", op, "Destroy", CeedOperatorDestroy_Metal));
  CeedCallBackend(CeedDestroy(&ceed));
  return CEED_ERROR_SUCCESS;
}

int CeedDestroy_Metal(Ceed ceed) {
  CeedMetal *m;

  CeedCallBackend(CeedGetData(ceed, &m));
  delete m;
  return CEED_ERROR_SUCCESS;
}

int CeedInit_Metal(const char *resource, Ceed ceed) {
  Ceed ceed_cpu;

  CeedCheck(!strcmp(resource, "/gpu/metal"), ceed, CEED_ERROR_BACKEND, "Metal backend cannot use resource: %s", resource);
  CeedMetal *m = new CeedMetal();

  m->device = MTLCreateSystemDefaultDevice();
  if (!m->device) {
    delete m;
    return CeedError(ceed, CEED_ERROR_UNSUPPORTED, "No Metal device");
  }
  m->queue = [m->device newCommandQueue];
  {
    NSError       *error = nil;
    id<MTLLibrary> lib   = [m->device newLibraryWithSource:@(kScatterSource) options:[MTLCompileOptions new] error:&error];
    if (!lib) {
      delete m;
      return CeedError(ceed, CEED_ERROR_BACKEND, "Metal scatter kernel: %s", error ? error.localizedDescription.UTF8String : "?");
    }
    m->scatter = [m->device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"ceed_metal_scatter"] error:&error];
  }
  if (const char *s = getenv("CEED_METAL_CHECK")) m->check = atol(s);
  if (const char *s = getenv("CEED_METAL_VERBOSE")) m->verbose = atoi(s);
  if (const char *s = getenv("CEED_METAL_DUMP")) m->dump = s;
  if (const char *s = getenv("CEED_METAL_SETUP_ON_GPU")) m->setup_on_gpu = atoi(s);
  if (const char *s = getenv("CEED_METAL_TIMING")) m->timing = atoi(s);
  if (const char *s = getenv("CEED_METAL_CPU_FIRST")) m->cpu_first = atol(s);
  if (const char *s = getenv("CEED_METAL_TG")) m->tg = atoi(s);
  if (const char *s = getenv("CEED_METAL_COOP")) m->coop = atoi(s);
  if (const char *s = getenv("CEED_METAL_UNROLL_Q")) m->unroll_q = atoi(s);

  {
    // CPU side (everything but the operator apply): LIBXSMM when compiled in, else the plain blocked backend
    const char *cpu = getenv("CEED_METAL_CPU");
    if (!cpu || CeedInit(cpu, &ceed_cpu)) {
      // Uncompiled backends stay registered as weak stubs at CEED_MAX_BACKEND_PRIORITY, so check the priority before choosing LIBXSMM
      size_t       n;
      char *const *resources;
      CeedInt     *priorities;
      bool         have_xsmm = false;

      CeedCallBackend(CeedRegistryGetList(&n, &resources, &priorities));
      for (size_t i = 0; i < n; i++) {
        if (!strcmp(resources[i], "/cpu/self/xsmm/blocked") && (unsigned int)priorities[i] < CEED_MAX_BACKEND_PRIORITY) have_xsmm = true;
      }
      CeedCallBackend(CeedInit(have_xsmm ? "/cpu/self/xsmm/blocked" : "/cpu/self/opt/blocked", &ceed_cpu));
    }
  }
  CeedCallBackend(CeedSetDelegate(ceed, ceed_cpu));
  CeedCallBackend(CeedSetOperatorFallbackCeed(ceed, ceed_cpu));
  CeedCallBackend(CeedDestroy(&ceed_cpu));
  CeedCallBackend(CeedSetData(ceed, m));
  CeedCallBackend(CeedSetBackendFunction(ceed, "Ceed", ceed, "Destroy", CeedDestroy_Metal));
  CeedCallBackend(CeedSetBackendFunction(ceed, "Ceed", ceed, "OperatorCreate", CeedOperatorCreate_Metal));
  return CEED_ERROR_SUCCESS;
}

}  // namespace

extern "C" CEED_INTERN int CeedRegister_Metal(void) { return CeedRegister("/gpu/metal", CeedInit_Metal, 100); }

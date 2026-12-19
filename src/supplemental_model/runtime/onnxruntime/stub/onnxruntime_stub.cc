// Copyright 2010-2021, Google Inc.
// All rights reserved.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are
// met:
//
//     * Redistributions of source code must retain the above copyright
// notice, this list of conditions and the following disclaimer.
//     * Redistributions in binary form must reproduce the above
// copyright notice, this list of conditions and the following disclaimer
// in the documentation and/or other materials provided with the
// distribution.
//     * Neither the name of Google Inc. nor the names of its
// contributors may be used to endorse or promote products derived from
// this software without specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
// "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
// LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
// A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
// OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
// SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
// LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
// DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
// THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
// (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
// OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

#include "onnxruntime_cxx_api.h"

namespace Ort {

Env::Env(OrtLoggingLevel logging_level, const char* logid) {
  (void)logging_level;
  (void)logid;
}

SessionOptions::SessionOptions() = default;

SessionOptions& SessionOptions::SetIntraOpNumThreads(int intra_op_num_threads) {
  (void)intra_op_num_threads;
  return *this;
}

SessionOptions& SessionOptions::SetInterOpNumThreads(int inter_op_num_threads) {
  (void)inter_op_num_threads;
  return *this;
}

SessionOptions& SessionOptions::SetGraphOptimizationLevel(
    GraphOptimizationLevel graph_optimization_level) {
  (void)graph_optimization_level;
  return *this;
}

MemoryInfo MemoryInfo::CreateCpu(OrtAllocatorType type, OrtMemType mem_type) {
  (void)type;
  (void)mem_type;
  return MemoryInfo();
}

RunOptions::RunOptions(std::nullptr_t) {}

std::vector<int64_t> TensorTypeAndShapeInfo::GetShape() const { return {}; }

TensorTypeAndShapeInfo Value::GetTensorTypeAndShapeInfo() const {
  return TensorTypeAndShapeInfo();
}

Session::Session(Env& env, const char* model_path,
                 const SessionOptions& options) {
  (void)env;
  (void)model_path;
  (void)options;
  throw Exception("ONNX Runtime is not available in this build");
}

std::vector<Value> Session::Run(const RunOptions& run_options,
                                const char* const* input_names, Value* inputs,
                                size_t input_count,
                                const char* const* output_names,
                                size_t output_count) {
  (void)run_options;
  (void)input_names;
  (void)inputs;
  (void)input_count;
  (void)output_names;
  (void)output_count;
  throw Exception("ONNX Runtime is not available in this build");
}

}  // namespace Ort

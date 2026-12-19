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

#ifndef MOZC_SUPPLEMENTAL_MODEL_RUNTIME_ONNXRUNTIME_STUB_ONNXRUNTIME_CXX_API_H_
#define MOZC_SUPPLEMENTAL_MODEL_RUNTIME_ONNXRUNTIME_STUB_ONNXRUNTIME_CXX_API_H_

#include <cstddef>
#include <cstdint>
#include <exception>
#include <string>
#include <vector>

enum OrtLoggingLevel {
  ORT_LOGGING_LEVEL_WARNING = 2,
};

enum OrtAllocatorType {
  OrtDeviceAllocator = 0,
};

enum OrtMemType {
  OrtMemTypeDefault = 0,
};

enum GraphOptimizationLevel {
  ORT_ENABLE_ALL = 99,
};

namespace Ort {

class Exception : public std::exception {
 public:
  explicit Exception(std::string message) : message_(std::move(message)) {}

  const char* what() const noexcept override { return message_.c_str(); }

 private:
  std::string message_;
};

class Env {
 public:
  Env(OrtLoggingLevel logging_level, const char* logid);
};

class SessionOptions {
 public:
  SessionOptions();

  SessionOptions& SetIntraOpNumThreads(int intra_op_num_threads);
  SessionOptions& SetInterOpNumThreads(int inter_op_num_threads);
  SessionOptions& SetGraphOptimizationLevel(
      GraphOptimizationLevel graph_optimization_level);
};

class MemoryInfo {
 public:
  static MemoryInfo CreateCpu(OrtAllocatorType type, OrtMemType mem_type);
};

class RunOptions {
 public:
  explicit RunOptions(std::nullptr_t);
};

class TensorTypeAndShapeInfo {
 public:
  std::vector<int64_t> GetShape() const;
};

class Value {
 public:
  template <typename T>
  static Value CreateTensor(const MemoryInfo& memory_info, T* data,
                            size_t element_count, const int64_t* shape,
                            size_t shape_len) {
    (void)memory_info;
    (void)data;
    (void)element_count;
    (void)shape;
    (void)shape_len;
    return Value();
  }

  template <typename T>
  const T* GetTensorData() const {
    return nullptr;
  }

  TensorTypeAndShapeInfo GetTensorTypeAndShapeInfo() const;
};

class Session {
 public:
  Session(Env& env, const char* model_path, const SessionOptions& options);

  std::vector<Value> Run(const RunOptions& run_options,
                         const char* const* input_names, Value* inputs,
                         size_t input_count, const char* const* output_names,
                         size_t output_count);
};

}  // namespace Ort

#endif  // MOZC_SUPPLEMENTAL_MODEL_RUNTIME_ONNXRUNTIME_STUB_ONNXRUNTIME_CXX_API_H_

#include "edgeai/ir/data_type.hpp"

namespace edgeai::ir {

std::size_t ElementSize(DataType dtype) {
    switch (dtype) {
        case DataType::kFloat32: return 4;
        case DataType::kFloat16: return 2;
        case DataType::kInt8:    return 1;
        case DataType::kUInt8:   return 1;
        case DataType::kInt32:   return 4;
        case DataType::kInt64:   return 8;
        case DataType::kBool:    return 1;
        case DataType::kUnknown: break;
    }
    return 0;
}

std::string ToString(DataType dtype) {
    switch (dtype) {
        case DataType::kFloat32: return "FP32";
        case DataType::kFloat16: return "FP16";
        case DataType::kInt8:    return "INT8";
        case DataType::kUInt8:   return "UINT8";
        case DataType::kInt32:   return "INT32";
        case DataType::kInt64:   return "INT64";
        case DataType::kBool:    return "BOOL";
        case DataType::kUnknown: break;
    }
    return "UNKNOWN";
}

}  // namespace edgeai::ir

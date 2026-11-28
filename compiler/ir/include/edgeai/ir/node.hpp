#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <variant>
#include <vector>

namespace edgeai::ir {

using NodeId = std::int32_t;
constexpr NodeId kInvalidNode = -1;

/// Operator attribute value (subset of ONNX AttributeProto).
using Attribute = std::variant<std::int64_t, float, std::string, std::vector<std::int64_t>,
                               std::vector<float>>;

/// A single operation in the computational graph.
/// Inputs/outputs reference tensors by name (SSA-style: each tensor has one producer).
struct Node {
    NodeId id = kInvalidNode;
    std::string name;
    std::string op_type;  ///< e.g. "Conv", "Relu", "FusedConvBnRelu".
    std::vector<std::string> inputs;
    std::vector<std::string> outputs;
    std::map<std::string, Attribute> attributes;
    bool removed = false;  ///< Tombstone set by passes; compacted by Graph::Compact().
};

}  // namespace edgeai::ir

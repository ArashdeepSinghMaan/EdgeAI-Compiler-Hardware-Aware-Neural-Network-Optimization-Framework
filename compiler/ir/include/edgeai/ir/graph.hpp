#pragma once

#include <optional>
#include <ostream>
#include <string>
#include <unordered_map>
#include <vector>

#include "edgeai/ir/node.hpp"
#include "edgeai/ir/tensor_info.hpp"

namespace edgeai::ir {

/// Directed acyclic dataflow graph: the central IR of the compiler.
class Graph {
public:
    explicit Graph(std::string name = "graph") : name_(std::move(name)) {}

    const std::string& name() const { return name_; }

    // --- Construction ------------------------------------------------------
    NodeId AddNode(Node node);
    void AddTensor(TensorInfo info);
    void AddInput(const std::string& tensor_name) { inputs_.push_back(tensor_name); }
    void AddOutput(const std::string& tensor_name) { outputs_.push_back(tensor_name); }

    // --- Queries -----------------------------------------------------------
    const std::vector<Node>& nodes() const { return nodes_; }
    std::vector<Node>& mutable_nodes() { return nodes_; }
    const std::vector<std::string>& inputs() const { return inputs_; }
    const std::vector<std::string>& outputs() const { return outputs_; }

    Node& node(NodeId id) { return nodes_.at(static_cast<std::size_t>(id)); }
    const Node& node(NodeId id) const { return nodes_.at(static_cast<std::size_t>(id)); }

    std::optional<TensorInfo> tensor(const std::string& name) const;
    TensorInfo* mutable_tensor(const std::string& name);
    const std::unordered_map<std::string, TensorInfo>& tensors() const { return tensors_; }

    /// Node that produces the tensor, or kInvalidNode for graph inputs / constants.
    NodeId Producer(const std::string& tensor_name) const;

    /// Live nodes that consume the tensor.
    std::vector<NodeId> Consumers(const std::string& tensor_name) const;

    std::size_t NumLiveNodes() const;

    // --- Mutation helpers --------------------------------------------------
    /// Replace every use of `from` with `to` in node inputs and graph outputs.
    void ReplaceAllUses(const std::string& from, const std::string& to);

    /// Drop tombstoned nodes and renumber ids densely.
    void Compact();

    /// Checks single-producer SSA property and that all inputs are defined.
    bool Validate(std::string* error = nullptr) const;

    void Print(std::ostream& os) const;

private:
    std::string name_;
    std::vector<Node> nodes_;
    std::unordered_map<std::string, TensorInfo> tensors_;
    std::vector<std::string> inputs_;
    std::vector<std::string> outputs_;
};

}  // namespace edgeai::ir

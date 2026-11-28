#include "edgeai/ir/graph.hpp"

#include <algorithm>
#include <unordered_set>

namespace edgeai::ir {

NodeId Graph::AddNode(Node node) {
    node.id = static_cast<NodeId>(nodes_.size());
    nodes_.push_back(std::move(node));
    return nodes_.back().id;
}

void Graph::AddTensor(TensorInfo info) {
    auto key = info.name;
    tensors_[key] = std::move(info);
}

std::optional<TensorInfo> Graph::tensor(const std::string& name) const {
    auto it = tensors_.find(name);
    if (it == tensors_.end()) return std::nullopt;
    return it->second;
}

TensorInfo* Graph::mutable_tensor(const std::string& name) {
    auto it = tensors_.find(name);
    return it == tensors_.end() ? nullptr : &it->second;
}

NodeId Graph::Producer(const std::string& tensor_name) const {
    for (const auto& n : nodes_) {
        if (n.removed) continue;
        if (std::find(n.outputs.begin(), n.outputs.end(), tensor_name) != n.outputs.end()) {
            return n.id;
        }
    }
    return kInvalidNode;
}

std::vector<NodeId> Graph::Consumers(const std::string& tensor_name) const {
    std::vector<NodeId> result;
    for (const auto& n : nodes_) {
        if (n.removed) continue;
        if (std::find(n.inputs.begin(), n.inputs.end(), tensor_name) != n.inputs.end()) {
            result.push_back(n.id);
        }
    }
    return result;
}

std::size_t Graph::NumLiveNodes() const {
    return static_cast<std::size_t>(
        std::count_if(nodes_.begin(), nodes_.end(), [](const Node& n) { return !n.removed; }));
}

void Graph::ReplaceAllUses(const std::string& from, const std::string& to) {
    for (auto& n : nodes_) {
        if (n.removed) continue;
        std::replace(n.inputs.begin(), n.inputs.end(), from, to);
    }
    std::replace(outputs_.begin(), outputs_.end(), from, to);
}

void Graph::Compact() {
    std::vector<Node> live;
    live.reserve(nodes_.size());
    for (auto& n : nodes_) {
        if (!n.removed) live.push_back(std::move(n));
    }
    for (std::size_t i = 0; i < live.size(); ++i) live[i].id = static_cast<NodeId>(i);
    nodes_ = std::move(live);
}

bool Graph::Validate(std::string* error) const {
    std::unordered_set<std::string> defined(inputs_.begin(), inputs_.end());
    for (const auto& [name, info] : tensors_) {
        if (info.is_constant) defined.insert(name);
    }
    std::unordered_set<std::string> produced;
    for (const auto& n : nodes_) {
        if (n.removed) continue;
        for (const auto& out : n.outputs) {
            if (!produced.insert(out).second) {
                if (error) *error = "tensor '" + out + "' has multiple producers";
                return false;
            }
            defined.insert(out);
        }
    }
    for (const auto& n : nodes_) {
        if (n.removed) continue;
        for (const auto& in : n.inputs) {
            if (!in.empty() && !defined.count(in)) {
                if (error) *error = "node '" + n.name + "' uses undefined tensor '" + in + "'";
                return false;
            }
        }
    }
    for (const auto& out : outputs_) {
        if (!defined.count(out)) {
            if (error) *error = "graph output '" + out + "' is never produced";
            return false;
        }
    }
    return true;
}

void Graph::Print(std::ostream& os) const {
    os << "Graph: " << name_ << "\n";
    for (const auto& n : nodes_) {
        if (n.removed) continue;
        os << "\nNode " << n.id << ": " << n.op_type << " (" << n.name << ")\n";
        for (const auto& in : n.inputs) os << "  Input:  " << in << "\n";
        for (const auto& out : n.outputs) {
            os << "  Output: " << out;
            if (auto t = tensor(out)) {
                os << "  Shape: [";
                for (std::size_t i = 0; i < t->shape.size(); ++i) {
                    os << (i ? ", " : "") << t->shape[i];
                }
                os << "]  Dtype: " << ToString(t->dtype);
            }
            os << "\n";
        }
    }
}

}  // namespace edgeai::ir

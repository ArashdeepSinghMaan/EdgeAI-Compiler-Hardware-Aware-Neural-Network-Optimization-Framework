#pragma once

#include "edgeai/ir/graph.hpp"

namespace edgeai::test {

inline ir::TensorInfo Fp32(const std::string& name, std::vector<std::int64_t> shape,
                           bool constant = false) {
    ir::TensorInfo t;
    t.name = name;
    t.shape = std::move(shape);
    t.dtype = ir::DataType::kFloat32;
    t.layout = ir::Layout::kNCHW;
    t.is_constant = constant;
    return t;
}

inline ir::Node MakeNode(const std::string& name, const std::string& op,
                         std::vector<std::string> in, std::vector<std::string> out) {
    ir::Node n;
    n.name = name;
    n.op_type = op;
    n.inputs = std::move(in);
    n.outputs = std::move(out);
    return n;
}

/// input -> Conv -> BN -> Relu -> MaxPool -> output
inline ir::Graph ConvBnReluPool() {
    ir::Graph g("perception_model");
    g.AddTensor(Fp32("input", {1, 3, 224, 224}));
    g.AddInput("input");
    for (auto c : {"w", "gamma", "beta", "mean", "var"}) g.AddTensor(Fp32(c, {32}, true));
    g.AddTensor(Fp32("conv_0", {1, 32, 112, 112}));
    g.AddTensor(Fp32("bn_0", {1, 32, 112, 112}));
    g.AddTensor(Fp32("relu_0", {1, 32, 112, 112}));
    g.AddTensor(Fp32("pool_0", {1, 32, 56, 56}));
    g.AddNode(MakeNode("conv0", "Conv", {"input", "w"}, {"conv_0"}));
    g.AddNode(MakeNode("bn0", "BatchNormalization", {"conv_0", "gamma", "beta", "mean", "var"}, {"bn_0"}));
    g.AddNode(MakeNode("relu0", "Relu", {"bn_0"}, {"relu_0"}));
    g.AddNode(MakeNode("pool0", "MaxPool", {"relu_0"}, {"pool_0"}));
    g.AddOutput("pool_0");
    return g;
}

}  // namespace edgeai::test

#include <gtest/gtest.h>

#include "edgeai/frontend/operator_registry.hpp"
#include "edgeai/frontend/shape_inference.hpp"
#include "edgeai/optimizer/pass_manager.hpp"
#include "edgeai/passes/constant_folding.hpp"
#include "edgeai/passes/conv_bn_relu_fusion.hpp"
#include "edgeai/passes/dead_node_elimination.hpp"
#include "test_helpers.hpp"

using namespace edgeai;

TEST(DeadNodeElimination, RemovesUnusedBranch) {
    auto g = test::ConvBnReluPool();
    g.AddNode(test::MakeNode("dead", "Sigmoid", {"relu_0"}, {"unused"}));
    EXPECT_EQ(g.NumLiveNodes(), 5u);
    passes::DeadNodeElimination dne;
    EXPECT_TRUE(dne.Run(g));
    g.Compact();
    EXPECT_EQ(g.NumLiveNodes(), 4u);
    EXPECT_TRUE(g.Validate());
}

TEST(ConvBnReluFusion, FusesChain) {
    auto g = test::ConvBnReluPool();
    passes::ConvBnReluFusion fusion;
    EXPECT_TRUE(fusion.Run(g));
    g.Compact();
    ASSERT_EQ(g.NumLiveNodes(), 2u);
    EXPECT_EQ(g.node(0).op_type, "FusedConvBnRelu");
    EXPECT_EQ(g.node(0).outputs, std::vector<std::string>{"relu_0"});
    EXPECT_EQ(g.node(0).inputs.size(), 6u);  // input, w, gamma, beta, mean, var
    EXPECT_EQ(g.node(1).op_type, "MaxPool");
    EXPECT_TRUE(g.Validate());
}

TEST(ConvBnReluFusion, SkipsWhenIntermediateHasMultipleConsumers) {
    auto g = test::ConvBnReluPool();
    g.AddNode(test::MakeNode("side", "Sigmoid", {"conv_0"}, {"side_out"}));
    g.AddOutput("side_out");
    passes::ConvBnReluFusion fusion;
    EXPECT_FALSE(fusion.Run(g));
}

TEST(ConstantFolding, PropagatesConstness) {
    ir::Graph g;
    g.AddTensor(test::Fp32("a", {4}, true));
    g.AddTensor(test::Fp32("b", {4}, true));
    g.AddTensor(test::Fp32("c", {4}));
    g.AddNode(test::MakeNode("add", "Add", {"a", "b"}, {"c"}));
    g.AddOutput("c");
    passes::ConstantFolding cf;
    EXPECT_TRUE(cf.Run(g));
    EXPECT_TRUE(g.tensor("c")->is_constant);
}

TEST(PassManager, RunsPipelineToFixedPoint) {
    auto g = test::ConvBnReluPool();
    g.AddNode(test::MakeNode("dead", "Sigmoid", {"pool_0"}, {"unused"}));
    optimizer::PassManager pm;
    pm.Add(std::make_unique<passes::DeadNodeElimination>());
    pm.Add(std::make_unique<passes::ConvBnReluFusion>());
    auto results = pm.Run(g);
    EXPECT_FALSE(results.empty());
    EXPECT_EQ(g.NumLiveNodes(), 2u);
}

TEST(ShapeInference, PropagatesThroughActivations) {
    ir::Graph g;
    g.AddTensor(test::Fp32("x", {1, 8, 16, 16}));
    g.AddInput("x");
    g.AddNode(test::MakeNode("r", "Relu", {"x"}, {"y"}));
    g.AddNode(test::MakeNode("s", "Sigmoid", {"y"}, {"z"}));
    g.AddOutput("z");
    EXPECT_EQ(frontend::InferShapes(g), 2);
    EXPECT_EQ(g.tensor("z")->shape, (std::vector<std::int64_t>{1, 8, 16, 16}));
}

TEST(OperatorRegistry, Phase1Subset) {
    EXPECT_EQ(frontend::SupportedOperators().size(), 15u);
    EXPECT_TRUE(frontend::IsSupported("Conv"));
    EXPECT_FALSE(frontend::IsSupported("LSTM"));
}

module TestFreeConstraintSlacks

using Test
using LinearAlgebra
using NLPModels
import NLPModelsModifiers

include("nls/simple-model.jl")

@testset "Free linear and nonlinear constraint rows" begin
  model = SimpleNLSModel()
  model.meta = NLPModelMeta(model.meta; lcon = [-Inf, 2.0, 1.0, -Inf], ucon = [Inf, 8.0, 1.0, Inf])
  for slack in (NLPModelsModifiers.SlackModel(model), NLPModelsModifiers.SlackNLSModel(model))
    # Row 4 is linear. Nonlinear row 2 is ranged and row 1 is free.
    rows = [4, 2, 1]
    @test slack.meta.lvar[3:end] == model.meta.lcon[rows]
    @test slack.meta.uvar[3:end] == model.meta.ucon[rows]
    x = [2.0, 3.0]
    s = [7.0, 5.0, 11.0]
    c = NLPModels.cons(model, x)
    c[rows] .-= s
    @test NLPModels.cons(slack, [x; s]) == c
    J = hcat(NLPModels.jac(model, x), -Matrix{Float64}(I, 4, 4)[:, rows])
    @test NLPModels.jac(slack, [x; s]) == J
    @test NLPModels.jtprod(slack, [x; s], c) ≈ J' * c
  end
end

end

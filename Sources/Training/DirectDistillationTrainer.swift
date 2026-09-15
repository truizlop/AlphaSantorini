//
//  DirectDistillationTrainer.swift
//  AlphaSantorini
//

import Foundation
import MLX
import MLXNN
import MLXOptimizers
import NeuralNetwork
import MCTS
import Santorini

public struct DirectDistillationConfig {
    public var studentFilters: Int
    public var studentResidualBlocks: Int
    public var teacherFilters: Int
    public var teacherResidualBlocks: Int
    public var teacherCheckpoint: URL
    public var resumeCheckpoint: URL?
    public var startIteration: Int
    public var iterations: Int
    public var gamesPerIteration: Int
    public var MCTSSimulations: Int
    public var selfPlayBatchSize: Int
    public var selfPlayConcurrency: Int
    public var batchTimeoutMicroseconds: UInt64
    public var maxMoves: Int
    public var batchSize: Int
    public var trainingStepsPerIteration: Int
    public var learningRate: Float
    public var replayBufferSize: Int
    public var symmetryAugmentation: Bool
    public var policyWeight: Float
    public var valueWeight: Float
    public var checkpointInterval: Int
    public var checkpointDirectory: URL

    public init(
        studentFilters: Int = 192,
        studentResidualBlocks: Int = 6,
        teacherFilters: Int = 256,
        teacherResidualBlocks: Int = 8,
        teacherCheckpoint: URL,
        resumeCheckpoint: URL? = nil,
        startIteration: Int = 0,
        iterations: Int = 100,
        gamesPerIteration: Int = 10,
        MCTSSimulations: Int = 200,
        selfPlayBatchSize: Int = 16,
        selfPlayConcurrency: Int = 10,
        batchTimeoutMicroseconds: UInt64 = 100,
        maxMoves: Int = 200,
        batchSize: Int = 64,
        trainingStepsPerIteration: Int = 100,
        learningRate: Float = 0.001,
        replayBufferSize: Int = 100_000,
        symmetryAugmentation: Bool = true,
        policyWeight: Float = 1.0,
        valueWeight: Float = 1.0,
        checkpointInterval: Int = 10,
        checkpointDirectory: URL
    ) {
        self.studentFilters = studentFilters
        self.studentResidualBlocks = studentResidualBlocks
        self.teacherFilters = teacherFilters
        self.teacherResidualBlocks = teacherResidualBlocks
        self.teacherCheckpoint = teacherCheckpoint
        self.resumeCheckpoint = resumeCheckpoint
        self.startIteration = startIteration
        self.iterations = iterations
        self.gamesPerIteration = gamesPerIteration
        self.MCTSSimulations = MCTSSimulations
        self.selfPlayBatchSize = selfPlayBatchSize
        self.selfPlayConcurrency = selfPlayConcurrency
        self.batchTimeoutMicroseconds = batchTimeoutMicroseconds
        self.maxMoves = maxMoves
        self.batchSize = batchSize
        self.trainingStepsPerIteration = trainingStepsPerIteration
        self.learningRate = learningRate
        self.replayBufferSize = replayBufferSize
        self.symmetryAugmentation = symmetryAugmentation
        self.policyWeight = policyWeight
        self.valueWeight = valueWeight
        self.checkpointInterval = checkpointInterval
        self.checkpointDirectory = checkpointDirectory
    }
}

public final class DirectDistillationTrainer {
    private let config: DirectDistillationConfig
    private let student: SantoriniNet
    private let teacher: SantoriniNet
    private var optimizer: Adam
    private var stateBuffer: [Santorini.GameState] = []
    private let selfPlay = SelfPlay()

    public init(config: DirectDistillationConfig) throws {
        self.config = config
        self.student = SantoriniNet(
            filters: config.studentFilters,
            residualBlocks: config.studentResidualBlocks
        )
        self.teacher = SantoriniNet(
            filters: config.teacherFilters,
            residualBlocks: config.teacherResidualBlocks
        )
        try teacher.load(from: config.teacherCheckpoint)
        if let resumeCheckpoint = config.resumeCheckpoint {
            try student.load(from: resumeCheckpoint)
        }
        student.train(false)
        teacher.train(false)
        self.optimizer = Adam(learningRate: config.learningRate)
    }

    public func train() async throws {
        try FileManager.default.createDirectory(
            at: config.checkpointDirectory,
            withIntermediateDirectories: true
        )

        print("Starting direct teacher distillation")
        print("Student: filters=\(config.studentFilters), residualBlocks=\(config.studentResidualBlocks)")
        print("Teacher: \(config.teacherCheckpoint.path)")
        if let resumeCheckpoint = config.resumeCheckpoint {
            print("Resumed student: \(resumeCheckpoint.path)")
        }

        let firstIteration = config.startIteration + 1
        let lastIteration = config.startIteration + config.iterations
        guard firstIteration <= lastIteration else {
            print("No distillation iterations requested.")
            return
        }

        for iteration in firstIteration ... lastIteration {
            print("""

                ============================================
                Distillation iteration \(iteration)
                ============================================
                """)
            await generateTeacherStates(iteration: iteration)
            trainStudent(iteration: iteration)

            if iteration % config.checkpointInterval == 0 {
                try saveCheckpoint(name: "checkpoint_\(iteration).safetensors")
            }
        }

        try saveCheckpoint(name: "final.safetensors")
        print("Direct distillation complete.")
    }

    private func generateTeacherStates(iteration: Int) async {
        print("Generating teacher-guided states...")
        teacher.train(false)
        let evaluator = BatchedEvaluator(
            net: teacher,
            maxBatchSize: config.selfPlayBatchSize,
            timeoutMicroseconds: config.batchTimeoutMicroseconds
        )

        let totalGames = max(1, config.gamesPerIteration)
        let concurrency = max(1, min(config.selfPlayConcurrency, totalGames))
        let baseSeed = UInt64(iteration) &* 11400714819323198485 &+ 13
        let selfPlay = self.selfPlay
        let teacher = self.teacher
        let mctsSimulations = config.MCTSSimulations
        let maxMoves = config.maxMoves
        var results: [SelfPlayResult] = []
        results.reserveCapacity(totalGames)

        await withTaskGroup(of: SelfPlayResult.self) { group in
            var launched = 0
            var completed = 0

            func launch(_ gameIndex: Int) {
                let seed = baseSeed &+ UInt64(gameIndex)
                group.addTask {
                    await selfPlay.runBatched(
                        evaluator: evaluator,
                        net: teacher,
                        iterations: mctsSimulations,
                        noise: nil,
                        useTemperature: true,
                        valueTargetStrategy: .terminalOutcome,
                        maxMoves: maxMoves,
                        seed: seed
                    )
                }
            }

            while launched < min(concurrency, totalGames) {
                launch(launched)
                launched += 1
            }

            while let result = await group.next() {
                results.append(result)
                completed += 1
                if completed % 10 == 0 || completed == totalGames {
                    print("Completed teacher games \(completed)/\(totalGames)")
                }
                if launched < totalGames {
                    launch(launched)
                    launched += 1
                }
            }
        }

        let states = results
            .filter { !$0.wasTruncated }
            .flatMap { $0.samples.map(\.state) }
        addStates(states)
        print("State buffer: \(stateBuffer.count) states (+\(states.count))")
    }

    private func addStates(_ states: [Santorini.GameState]) {
        stateBuffer.append(contentsOf: states)
        if stateBuffer.count > config.replayBufferSize {
            stateBuffer.removeFirst(stateBuffer.count - config.replayBufferSize)
        }
    }

    private func trainStudent(iteration: Int) {
        guard stateBuffer.count >= config.batchSize else {
            print("Not enough states in buffer (\(stateBuffer.count)/\(config.batchSize)); skipping training.")
            return
        }

        print("Training student against teacher outputs...")
        student.train(true)
        teacher.train(false)

        var totalPolicyLoss: Float = 0
        var totalValueLoss: Float = 0
        var totalKL: Float = 0
        var lastPolicyLoss: Float = 0
        var lastValueLoss: Float = 0
        var lastKL: Float = 0

        for step in 1 ... config.trainingStepsPerIteration {
            let states = sampleStates(batchSize: config.batchSize)
            let batchStates = config.symmetryAugmentation
                ? states.flatMap { state in BoardSymmetry.allCases.map { state.transformed(by: $0) } }
                : states

            let encodedStates = batchStates.map { $0.encoded() }
            let teacherOutput = teacher.evaluateBatch(encodedStates)
            let teacherPolicies = zip(batchStates, teacherOutput.policies).map { state, policy in
                legalNormalizedPolicy(policy, for: state)
            }
            let teacherValues = teacherOutput.values

            let flatStates = encodedStates.flatMap { $0.flatMap { $0.flatMap { $0 } } }
            let input = MLXArray(flatStates, [batchStates.count, 5, 5, 9])
            let targetPolicies = MLXArray(
                teacherPolicies.flatMap { $0 },
                [batchStates.count, Action.total]
            )
            let targetValues = MLXArray(teacherValues, [batchStates.count, 1])

            var stepPolicyLoss: MLXArray?
            var stepValueLoss: MLXArray?
            var stepKL: MLXArray?

            let (_, grad) = valueAndGrad(model: student) { student, input, targets in
                let splits = targets.split(indices: [Action.total], axis: 1)
                let (studentLogits, studentValue) = student(input)
                let policyLoss = self.policyCrossEntropy(
                    logits: studentLogits,
                    target: splits[0]
                )
                let valueLoss = mseLoss(
                    predictions: studentValue,
                    targets: splits[1],
                    reduction: .mean
                )
                stepPolicyLoss = policyLoss
                stepValueLoss = valueLoss
                stepKL = self.policyKLDivergence(
                    logits: studentLogits,
                    target: splits[0]
                )
                return self.config.policyWeight * policyLoss + self.config.valueWeight * valueLoss
            }(student, input, concatenated([targetPolicies, targetValues], axis: 1))

            optimizer.update(model: student, gradients: grad)
            eval(student, optimizer)

            if let stepPolicyLoss, let stepValueLoss, let stepKL {
                eval(stepPolicyLoss, stepValueLoss, stepKL)
                lastPolicyLoss = stepPolicyLoss.item(Float.self)
                lastValueLoss = stepValueLoss.item(Float.self)
                lastKL = stepKL.item(Float.self)
                totalPolicyLoss += lastPolicyLoss
                totalValueLoss += lastValueLoss
                totalKL += lastKL
            }

            if step == 1 || step % 50 == 0 || step == config.trainingStepsPerIteration {
                print(String(
                    format: "Step %4d: policy_loss=%.4f value_loss=%.4f policy_kl=%.4f",
                    step,
                    lastPolicyLoss,
                    lastValueLoss,
                    lastKL
                ))
            }
        }

        let steps = Float(config.trainingStepsPerIteration)
        print(String(
            format: "Distill iteration %d ended: policy_loss=%.4f (mean %.4f), value_loss=%.4f (mean %.4f), policy_kl=%.4f (mean %.4f)",
            iteration,
            lastPolicyLoss,
            totalPolicyLoss / steps,
            lastValueLoss,
            totalValueLoss / steps,
            lastKL,
            totalKL / steps
        ))
        student.train(false)
    }

    private func sampleStates(batchSize: Int) -> [Santorini.GameState] {
        let actual = min(batchSize, stateBuffer.count)
        if actual == stateBuffer.count {
            return stateBuffer.shuffled()
        }
        var indices = Set<Int>()
        indices.reserveCapacity(actual)
        while indices.count < actual {
            indices.insert(Int.random(in: 0 ..< stateBuffer.count))
        }
        return indices.map { stateBuffer[$0] }
    }

    private func legalNormalizedPolicy(
        _ policy: [Float],
        for state: Santorini.GameState
    ) -> [Float] {
        var result = Array<Float>(repeating: 0, count: Action.total)
        var sum: Float = 0
        for action in state.legalActions {
            let index = action.encoded()
            let probability = max(0, policy[index])
            result[index] = probability
            sum += probability
        }
        guard sum > 0, sum.isFinite else {
            let legal = state.legalActions
            guard !legal.isEmpty else { return result }
            let uniform = Float(1) / Float(legal.count)
            for action in legal {
                result[action.encoded()] = uniform
            }
            return result
        }
        for index in result.indices where result[index] > 0 {
            result[index] /= sum
        }
        return result
    }

    private func policyCrossEntropy(
        logits: MLXArray,
        target: MLXArray
    ) -> MLXArray {
        let batchSize = max(1, logits.shape[0])
        let mask = target .> 0
        let maskedLogits = MLX.where(mask, logits, MLXArray(-1e9))
        let logProbs = logSoftmax(maskedLogits, axis: -1)
        return -sum(target * logProbs) / Float(batchSize)
    }

    private func policyKLDivergence(
        logits: MLXArray,
        target: MLXArray
    ) -> MLXArray {
        let batchSize = max(1, logits.shape[0])
        let mask = target .> 0
        let maskedLogits = MLX.where(mask, logits, MLXArray(-1e9))
        let logProbs = logSoftmax(maskedLogits, axis: -1)
        let eps: Float = 1e-8
        let targetLog = log(target + eps)
        return sum(target * (targetLog - logProbs)) / Float(batchSize)
    }

    private func saveCheckpoint(name: String) throws {
        let url = config.checkpointDirectory.appending(path: name)
        try student.save(to: url)
        print("Checkpoint saved: \(name)")
    }
}

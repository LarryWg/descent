import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.io.DataInputStream
import java.io.File
import java.nio.FloatBuffer
import java.nio.LongBuffer

private fun score(
    session: OrtSession,
    inputs: Map<String, OnnxTensor>,
    n: Int,
    expected: Int,
): Long {
    val start = System.nanoTime()
    val values = session.run(inputs).use { it[0].value as FloatArray }
    val elapsed = System.nanoTime() - start
    require(values.size == n && values.all { it.isFinite() })
    require(values.indices.maxBy { values[it] } == expected)
    return elapsed
}

private fun report(name: String, times: List<Long>) {
    val sorted = times.sorted()
    val n = sorted.size
    require(n > 0)
    println("$name $n ${sorted[(n - 1) / 2]} ${sorted[(95 * n - 1) / 100]} ${times.sum()}")
}

// A fixture contains synthetic requests and tensors. No Android input events.
private fun replay(
    env: OrtEnvironment,
    full: OrtSession,
    branch: OrtSession,
    input: DataInputStream,
) {
    val first = mutableListOf<Long>()
    val repeated = mutableListOf<Long>()
    val cached = mutableListOf<Long>()
    val requests = input.readInt()
    val warmup = input.readInt()
    require(requests in 9..1024 && warmup in 1 until requests)
    repeat(requests) { request ->
        val steps = input.readInt()
        require(steps in 1..32)
        var goal = longArrayOf()
        repeat(steps) { step ->
            val expected = input.readInt()
            val n = input.readInt()
            val width = input.readInt()
            val features = input.readInt()
            val count = input.readInt()
            require(n in 1..24 && width in 3..96 && features == 70 && count == n)
            require(expected in 0 until n && (expected != 0 || step == steps - 1))
            val ids = LongArray(n * width) { input.readLong() }
            val mask = LongArray(n * width) { input.readLong() }
            require(ids.indices.all { mask[it] == if (ids[it] == 0L) 0L else 1L })
            val current = ids.copyOf(width)
            if (step == 0) goal = current
            require(goal.contentEquals(current))
            val values = FloatArray(n * features) { input.readFloat() }
            require(values.all { it.isFinite() })
            val shape = longArrayOf(n.toLong(), width.toLong())
            val feeds = mutableMapOf<String, OnnxTensor>()
            try {
                feeds["ids"] = OnnxTensor.createTensor(env, LongBuffer.wrap(ids), shape)
                feeds["mask"] = OnnxTensor.createTensor(env, LongBuffer.wrap(mask), shape)
                feeds["counts"] = OnnxTensor.createTensor(
                    env, LongBuffer.wrap(longArrayOf(n.toLong())), longArrayOf(1)
                )
                feeds["features"] = OnnxTensor.createTensor(
                    env, FloatBuffer.wrap(values), longArrayOf(n.toLong(), features.toLong())
                )
                val actions = mapOf("features" to feeds.getValue("features"))
                // Alternate execution order on subsequent frames.
                val before = step > 0 && (request + step) % 2 == 0
                val early = if (before) score(branch, actions, n, expected) else 0L
                val direct = score(full, feeds, n, expected)
                val late = if (step > 0 && !before) score(branch, actions, n, expected) else 0L
                if (request >= warmup) {
                    if (step == 0) first.add(direct)
                    else {
                        repeated.add(direct)
                        cached.add(early + late)
                    }
                }
            } finally {
                feeds.values.forEach { it.close() }
            }
        }
    }
    require(input.read() == -1)
    report("first", first)
    report("repeated", repeated)
    report("cached", cached)
}

fun main(args: Array<String>) {
    require(args.size == 1)
    val folder = File(args[0])
    val env = OrtEnvironment.getEnvironment()
    OrtSession.SessionOptions().use { options ->
        options.setIntraOpNumThreads(2)
        options.setInterOpNumThreads(1)
        env.createSession(File(folder, "model.int8.onnx").path, options).use { full ->
            env.createSession(File(folder, "actions.int8.onnx").path, options).use { branch ->
                DataInputStream(File(folder, "timing.bin").inputStream().buffered()).use { input ->
                    replay(env, full, branch, input)
                }
            }
        }
    }
}

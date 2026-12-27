import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.io.DataInputStream
import java.io.File
import java.nio.FloatBuffer
import java.nio.LongBuffer

// The host supplies tensors from the disposable Android lab.
private fun measure(
    env: OrtEnvironment,
    session: OrtSession,
    input: DataInputStream,
    times: MutableList<Double>,
    n: Int,
    live: Boolean = false,
): Boolean {
    val width = input.readInt()
    val features = input.readInt()
    val count = input.readInt()
    val expected = if (live) null else input.readInt()
    require(n in 1..256 && width in 1..96 && features in 1..512)
    require(count in 1..n && (expected == null || expected in 0 until count))
    val shape = longArrayOf(n.toLong(), width.toLong())
    fun strings() = OnnxTensor.createTensor(
        env, LongBuffer.wrap(LongArray(n * width) { input.readLong() }), shape
    )
    val values = mutableMapOf<String, OnnxTensor>()
    try {
        values["ids"] = strings()
        values["mask"] = strings()
        values["features"] = OnnxTensor.createTensor(
            env, FloatBuffer.wrap(FloatArray(n * features) { input.readFloat() }),
            longArrayOf(n.toLong(), features.toLong())
        )
        values["counts"] = OnnxTensor.createTensor(
            env, LongBuffer.wrap(longArrayOf(count.toLong())), longArrayOf(1)
        )
        val begin = System.nanoTime()
        val result = session.run(values).use { outputs ->
            val scores = outputs[0].value as FloatArray
            require(scores.size == n && scores.all { it.isFinite() })
            scores.copyOf(count)
        }
        times.add((System.nanoTime() - begin) / 1_000_000.0)
        if (live) {
            println("${times.last()} ${result.joinToString(" ")}")
            System.out.flush()
        }
        return expected == null || expected == result.indices.maxBy { result[it] }
    } finally {
        values.values.forEach { it.close() }
    }
}

fun main(args: Array<String>) {
    require(args.size == 2)
    val env = OrtEnvironment.getEnvironment()
    val started = System.nanoTime()
    OrtSession.SessionOptions().use { options ->
        options.setIntraOpNumThreads(2)
        options.setInterOpNumThreads(1)
        env.createSession(args[0], options).use { session ->
            val load = (System.nanoTime() - started) / 1_000_000.0
            val times = mutableListOf<Double>()
            if (args[1] == "-") {
                val input = DataInputStream(System.`in`.buffered())
                println("READY")
                System.out.flush()
                while (true) {
                    val n = input.readInt()
                    if (n == 0) break
                    times.clear()
                    measure(env, session, input, times, n, live = true)
                }
                return
            }
            var agreement = 0
            DataInputStream(File(args[1]).inputStream().buffered()).use { data ->
                val records = data.readInt()
                require(records in 9..1024)
                repeat(records) {
                    if (measure(env, session, data, times, data.readInt())) agreement++
                }
                require(data.read() == -1)
            }
            val measured = times.drop(8).sorted()
            val median = measured[measured.size / 2]
            val p95 = measured[(measured.size * 95 - 1) / 100]
            println("Loaded in $load ms. Agreed $agreement/${times.size}.")
            println("After warmup n=${measured.size} p50=$median ms p95=$p95 ms")
        }
    }
}

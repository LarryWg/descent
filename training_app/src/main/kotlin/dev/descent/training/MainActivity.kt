package dev.descent.training

import android.app.Activity
import android.content.res.ColorStateList
import android.graphics.Color
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.graphics.drawable.RippleDrawable
import android.os.Bundle
import android.view.Gravity
import android.view.View
import android.view.WindowInsets
import android.view.WindowInsetsController
import android.widget.Button
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import android.window.OnBackInvokedDispatcher
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import kotlin.math.roundToInt
import kotlin.random.Random

class MainActivity : Activity() {
    private val family by lazy { intent.getStringExtra("family") ?: "kitchen" }
    private val seed by lazy { intent.getIntExtra("seed", 0) }
    private val catalog by lazy {
        val text = assets.open("catalog.json").bufferedReader().use { it.readText() }
        JSONObject(text).getJSONObject(family)
    }
    private val path = mutableListOf<String>()
    private val fields = mutableListOf<TextView>()
    private val receipt by lazy { File(filesDir, "state.json") }
    private val accent by lazy {
        Color.parseColor(when (family) {
            "library" -> "#334C99"
            "gallery" -> "#714186"
            else -> "#126455"
        })
    }
    private var generation = 0L
    private var offset = 0
    private val terminal get() = path.size == catalog.getJSONArray("headings").length()
    private fun dp(value: Int) = (resources.displayMetrics.density * value).roundToInt()

    override fun onCreate(state: Bundle?) {
        super.onCreate(state)
        if (android.os.Build.VERSION.SDK_INT < 35) {
            @Suppress("DEPRECATION")
            window.setDecorFitsSystemWindows(false)
        }
        render()
        val bars = WindowInsetsController.APPEARANCE_LIGHT_STATUS_BARS or
            WindowInsetsController.APPEARANCE_LIGHT_NAVIGATION_BARS
        window.insetsController?.setSystemBarsAppearance(bars, bars)
        onBackInvokedDispatcher.registerOnBackInvokedCallback(
            OnBackInvokedDispatcher.PRIORITY_DEFAULT
        ) { back() }
    }

    private fun back() {
        if (path.isNotEmpty()) {
            path.removeAt(path.lastIndex)
            render()
        }
    }

    private fun options(): List<String> {
        var node = catalog.get("items")
        for (name in path) {
            node = if (node is JSONObject) node.get(name) else catalog.getJSONObject("topics")
        }
        return when (val choices = node) {
            is JSONArray -> List(choices.length()) { choices.getString(it) }
            is JSONObject -> choices.keys().asSequence().sorted().toList()
            else -> error("Invalid catalog")
        }
    }

    private fun label(text: String, size: Float, color: Int, bold: Boolean = false) =
        TextView(this).also {
            it.text = text
            it.textSize = size
            it.setTextColor(color)
            if (bold) it.typeface = Typeface.DEFAULT_BOLD
            it.setPadding(dp(6), dp(4), dp(6), dp(4))
            fields.add(it)
        }

    private fun button(name: String, centered: Boolean, onClick: () -> Unit) = Button(this).also {
        it.text = name
        it.isAllCaps = false
        it.setTextColor(accent)
        it.textSize = 16f
        it.typeface = Typeface.create("sans-serif-medium", Typeface.NORMAL)
        it.stateListAnimator = null
        it.minWidth = 0
        it.minHeight = dp(58)
        it.setPadding(dp(14), dp(12), dp(14), dp(12))
        it.gravity = if (centered) Gravity.CENTER else Gravity.START or Gravity.CENTER_VERTICAL
        val shape = GradientDrawable().apply {
            setColor(Color.WHITE)
            cornerRadius = dp(14).toFloat()
            setStroke(dp(1), Color.rgb(215, 222, 230))
        }
        it.background = RippleDrawable(ColorStateList.valueOf(0x22253B58), shape, null)
        it.setOnClickListener { onClick() }
        it.layoutParams = LinearLayout.LayoutParams(0, -1, 1f).apply {
            setMargins(dp(5), dp(5), dp(5), dp(5))
        }
        fields.add(it)
    }

    private fun render() {
        receipt.delete()
        generation = android.os.SystemClock.elapsedRealtimeNanos()
        offset += fields.size
        fields.clear()
        val rng = Random(seed xor path.hashCode())
        val page = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(14), dp(16), dp(14), dp(16))
        }
        val scroll = ScrollView(this).apply {
            setBackgroundColor(Color.rgb(244, 247, 250))
            setOnApplyWindowInsetsListener { view, insets ->
                val bars = insets.getInsets(WindowInsets.Type.systemBars() or WindowInsets.Type.displayCutout())
                view.setPadding(bars.left, bars.top, bars.right, bars.bottom)
                insets
            }
            addView(page)
        }
        page.addView(label(catalog.getString("name"), 16f, accent, true))
        val title = if (terminal) path.last() else catalog.getJSONArray("headings").getString(path.size)
        page.addView(label(title, 28f, Color.rgb(20, 33, 50), true))
        if (path.isNotEmpty()) {
            val trail = if (terminal) path.dropLast(1) else path
            page.addView(label(trail.joinToString("  /  "), 16f, Color.rgb(67, 81, 96)))
        }
        page.addView(View(this), -1, dp(16))
        if (terminal) {
            val items = catalog.getJSONObject("topics").getJSONArray(title)
            val answer = items.getString(path.hashCode().mod(items.length()))
            page.addView(label(answer, 24f, accent, true))
        } else {
            val columns = if (rng.nextBoolean()) 1 else 2
            for (names in options().shuffled(rng).chunked(columns)) {
                val row = LinearLayout(this)
                for (name in names) {
                    row.addView(button(name, columns > 1) {
                        path.add(name)
                        render()
                    })
                }
                page.addView(row)
            }
        }
        if (path.isNotEmpty()) {
            page.addView(View(this), -1, dp(12))
            val actions = LinearLayout(this)
            actions.addView(button("Back", true) { back() })
            page.addView(actions)
        }
        setContentView(scroll)
        page.addOnLayoutChangeListener { _, _, _, _, _, _, _, _, _ -> publish() }
        scroll.setOnScrollChangeListener { _, _, _, _, _ -> publish() }
    }

    override fun onWindowFocusChanged(hasFocus: Boolean) {
        super.onWindowFocusChanged(hasFocus)
        if (hasFocus) publish() else receipt.delete()
    }

    // Read only the actual route and the positions of currently rendered views.
    private fun publish() {
        if (!hasWindowFocus() || fields.isEmpty() || fields.any { !it.isLaidOut }) return
        val rows = JSONArray()
        for (field in fields) {
            val xy = IntArray(2)
            field.getLocationOnScreen(xy)
            val bounds = listOf(xy[0], xy[1], xy[0] + field.width, xy[1] + field.height)
            rows.put(JSONArray().put(field.text.toString()).put(field.isClickable).put(JSONArray(bounds)))
        }
        val size = windowManager.currentWindowMetrics.bounds
        val state = JSONObject().put("family", family).put("seed", seed)
            .put("generation", generation).put("offset", offset).put("path", JSONArray(path))
            .put("terminal", terminal).put("rows", rows)
            .put("width", size.width()).put("height", size.height())
        val pending = File(filesDir, "state.tmp")
        pending.writeText(state.toString())
        check(pending.renameTo(receipt))
    }
}

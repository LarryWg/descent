package dev.descent.training

import android.app.Activity
import android.graphics.Color
import android.graphics.Rect
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.os.Bundle
import android.os.SystemClock
import android.text.Editable
import android.text.TextWatcher
import android.view.Gravity
import android.view.View
import android.view.WindowInsets
import android.view.WindowInsetsController
import android.widget.Button
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import android.window.OnBackInvokedDispatcher
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import kotlin.math.roundToInt

class SearchActivity : Activity() {
    private val seed by lazy { intent.getIntExtra("seed", 0) }
    private val family by lazy { intent.getStringExtra("family") ?: "flora" }
    private val catalog by lazy {
        val data = assets.open("search_catalog.json").bufferedReader().use { it.readText() }
        JSONObject(data).getJSONObject(family)
    }
    private val topics by lazy { catalog.getJSONObject("topics") }
    private val records by lazy {
        fun keys(name: String) = catalog.getJSONArray(name).let { entries ->
            List(entries.length()) { entries.getString(it) }
        }
        keys("groups").flatMap { group -> keys("items").map { "$group $it" } }
    }
    private val controls = mutableListOf<View>()
    private val receipt by lazy { File(filesDir, "search.json") }
    private val accent = Color.rgb(32, 79, 116)
    private var previous = ""
    private var page = "search"
    private var query = ""
    private var order = ""
    private var item = ""
    private var topic = ""
    private var returned = ""
    private var returnedOrder = ""
    private var offset = 0

    private fun dp(n: Int) = (resources.displayMetrics.density * n).roundToInt()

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
        ) {
            when (page) {
                "detail" -> {
                    topic = ""
                    page = "item"
                }
                "item" -> {
                    returned = item
                    returnedOrder = order
                    item = ""
                    page = "results"
                }
                else -> home()
            }
            render()
        }
    }

    private fun home() {
        page = "search"
        query = ""
        item = ""
        topic = ""
        order = ""
        returned = ""
        returnedOrder = ""
        offset = 0
    }

    private fun LinearLayout.heading(text: String, size: Int) {
        addView(TextView(this@SearchActivity).also {
            it.text = text
            it.textSize = size.toFloat()
            it.setTextColor(if (size > 20) Color.rgb(24, 39, 59) else accent)
            if (size > 20) it.typeface = Typeface.DEFAULT_BOLD
            it.setPadding(dp(6), dp(7), dp(6), dp(7))
            controls.add(it)
        })
    }

    private fun LinearLayout.button(title: String, height: Int = 56, action: () -> Unit): Button {
        val button = Button(this@SearchActivity).apply {
            text = title
            textSize = 16f
            isAllCaps = false
            stateListAnimator = null
            setTextColor(accent)
            background = GradientDrawable().apply {
                setColor(Color.WHITE)
                cornerRadius = dp(12).toFloat()
                setStroke(dp(1), Color.rgb(204, 218, 231))
            }
            val pair = this@button.orientation == LinearLayout.HORIZONTAL
            gravity = if (pair) Gravity.CENTER else Gravity.START or Gravity.CENTER_VERTICAL
            setPadding(dp(14), 0, dp(14), 0)
            layoutParams = LinearLayout.LayoutParams(if (pair) 0 else -1, dp(height), if (pair) 1f else 0f)
                .apply { setMargins(dp(4), dp(4), dp(4), dp(4)) }
            setOnClickListener {
                action()
                render()
            }
        }
        addView(button)
        controls.add(button)
        return button
    }

    private fun search(root: LinearLayout) {
        root.heading("Find an entry", 27)
        val field = EditText(this).apply {
            hint = "Search catalog"
            isSingleLine = true
            showSoftInputOnFocus = false
            setText(query)
            setSelection(query.length)
        }
        controls.add(field)
        root.addView(field, -1, dp(64))
        val submit = root.button("Search") { page = "results" }
        fun update() {
            query = field.text.toString()
            submit.isEnabled = query.isNotEmpty()
            submit.alpha = if (submit.isEnabled) 1f else 0.5f
        }
        update()
        field.addTextChangedListener(object : TextWatcher {
            override fun afterTextChanged(s: Editable?) = update()
            override fun beforeTextChanged(s: CharSequence?, start: Int, count: Int, after: Int) = Unit
            override fun onTextChanged(s: CharSequence?, start: Int, before: Int, count: Int) = Unit
        })
        root.button("Browse all") {
            query = ""
            page = "results"
        }
        root.button("Search tips") { page = "tips" }
        field.requestFocus()
    }

    private fun results(root: LinearLayout) {
        val filtered = records.filter { it.contains(query, ignoreCase = true) }
        val entries = when (order) {
            "Sort A to Z" -> filtered.sorted()
            "Sort Z to A" -> filtered.sortedDescending()
            else -> filtered.drop(seed % 12) + filtered.take(seed % 12)
        }
        val title = if (query.isBlank()) "All entries" else "Results for $query"
        root.heading(title, 24)
        val toolbar = LinearLayout(this)
        for (sort in listOf("Sort A to Z", "Sort Z to A")) {
            val control = toolbar.button(sort) {
                order = sort
                offset = 0
            }
            if (order == sort) {
                control.isEnabled = false
                control.setTextColor(Color.rgb(44, 110, 70))
                control.typeface = Typeface.DEFAULT_BOLD
            }
        }
        root.addView(toolbar)
        root.heading("${entries.size} entries", 16)
        val pane = object : ScrollView(this) {
            // Preserve native drag while removing velocity-dependent drift.
            override fun fling(velocityY: Int) = Unit
        }
        // Edge stretch can consume the next tap on the last result.
        pane.overScrollMode = View.OVER_SCROLL_NEVER
        pane.contentDescription = title
        controls.add(pane)
        val list = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
        for (name in entries) {
            list.button(name, 72 + 6 * (seed % 3)) {
                offset = pane.scrollY
                item = name
                page = "item"
            }
        }
        pane.addView(list)
        root.addView(pane, LinearLayout.LayoutParams(-1, 0, 1f))
        if (offset > 0) pane.post { pane.scrollTo(0, offset) }
    }

    private fun render() {
        receipt.delete()
        previous = ""
        controls.clear()
        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setBackgroundColor(Color.rgb(244, 247, 250))
            setOnApplyWindowInsetsListener { view, insets ->
                val bars = insets.getInsets(WindowInsets.Type.systemBars() or WindowInsets.Type.displayCutout())
                view.setPadding(dp(16) + bars.left, dp(12) + bars.top, dp(16) + bars.right, dp(12) + bars.bottom)
                insets
            }
        }
        root.heading(catalog.getString("name"), 18)
        when (page) {
            "search" -> search(root)
            "results" -> results(root)
            "tips" -> {
                root.heading("Search tips", 26)
                root.heading("Enter one word to narrow the catalog. Return with Back.", 17)
            }
            else -> {
                root.heading(item, 27)
                if (page == "detail") {
                    root.heading(topic, 21)
                    root.heading(topics.getString(topic), 18)
                }
                for (option in topics.keys().asSequence().sorted()) {
                    if (option != topic) root.button(option) {
                        topic = option
                        page = "detail"
                    }
                }
                root.button("New search") { home() }
            }
        }
        setContentView(root)
        root.viewTreeObserver.addOnPreDrawListener {
            if (root.isAttachedToWindow && hasWindowFocus()) publish()
            true
        }
    }

    override fun onWindowFocusChanged(hasFocus: Boolean) {
        super.onWindowFocusChanged(hasFocus)
        if (!hasFocus) {
            previous = ""
            receipt.delete()
        } else window.decorView.invalidate()
    }

    private fun publish() {
        val rows = JSONArray()
        for (view in controls) {
            val box = Rect()
            if (!view.getGlobalVisibleRect(box) || box.height() * 4 < view.height * 3) continue
            val role = when (view) {
                is ScrollView -> "pane"
                is EditText -> "field"
                is Button -> "Button"
                else -> "TextView"
            }
            val label = when (view) {
                is EditText -> if (view.text.isEmpty()) view.hint else view.text
                is TextView -> view.text
                else -> view.contentDescription
            }
            val state = when (view) {
                is EditText -> when {
                    !view.isFocused -> ""
                    view.text.isEmpty() -> "type focused"
                    else -> "focused occupied"
                }
                is ScrollView -> listOfNotNull(
                    "forward".takeIf { view.canScrollVertically(1) },
                    "backward".takeIf { view.canScrollVertically(-1) }
                ).joinToString("/")
                is Button -> if (view.isEnabled) "tap" else ""
                else -> ""
            }
            val bounds = JSONArray(listOf(box.left, box.top, box.right, box.bottom))
            rows.put(JSONArray().put(label.toString()).put(role).put(state).put(bounds))
        }
        val result = JSONObject().put("family", family).put("seed", seed).put("page", page)
            .put("query", query).put("order", order).put("item", item).put("topic", topic)
            .put("returned", returned).put("returnedOrder", returnedOrder).put("rows", rows)
        val body = result.toString()
        if (body == previous) return
        result.put("generation", SystemClock.elapsedRealtimeNanos())
        val pending = File(filesDir, "search.tmp")
        pending.writeText(result.toString())
        check(pending.renameTo(receipt))
        previous = body
    }
}

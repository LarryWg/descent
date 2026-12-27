package dev.descent.training

import android.app.Activity
import android.graphics.Color
import android.os.Bundle
import android.view.Gravity
import android.view.View
import android.view.WindowInsetsController
import android.widget.ArrayAdapter
import android.widget.ImageButton
import android.widget.LinearLayout
import android.widget.Spinner
import android.widget.Switch
import android.widget.TextView
import kotlin.math.roundToInt

/** An offline report with temporary controls. All extras describe visible content. */
class ReportActivity : Activity() {
    override fun onCreate(state: Bundle?) {
        super.onCreate(state)
        fun label(key: String) = intent.getStringExtra(key)
            ?.takeIf { it.matches(Regex("[A-Za-z0-9][A-Za-z0-9_]{0,77}")) }
            ?.replace('_', ' ')
        val title = label("title") ?: return finish()
        fun dp(n: Int) = (n * resources.displayMetrics.density).roundToInt()
        fun text(value: String, size: Int, color: Int) = TextView(this).apply {
            text = value
            textSize = size.toFloat()
            setTextColor(color)
            setPadding(dp(18), dp(14), dp(18), dp(14))
            gravity = Gravity.CENTER_VERTICAL
        }
        val dark = Color.rgb(29, 39, 47)
        val accent = Color.rgb(12, 91, 105)
        val page = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(8), dp(48), dp(8), dp(16))
            setBackgroundColor(Color.rgb(246, 248, 251))
        }
        page.addView(ImageButton(this).apply {
            setImageResource(android.R.drawable.ic_menu_revert)
            setColorFilter(dark)
            contentDescription = label("up") ?: return finish()
            setBackgroundColor(Color.TRANSPARENT)
            setOnClickListener { finish() }
        }, dp(60), dp(52))
        page.addView(text(title, 28, dark))
        fun row(value: String) = LinearLayout(this).apply {
            gravity = Gravity.CENTER_VERTICAL
            minimumHeight = dp(68)
            addView(text(value, 18, dark), LinearLayout.LayoutParams(0, -2, 1f))
            setBackgroundColor(Color.rgb(224, 237, 241))
            setOnClickListener { finish() }
        }
        val selection = label("selection")
        val toggle = label("toggle")
        when {
            selection != null -> {
                val entries = listOf(selection, label("alternative") ?: return finish())
                page.addView(Spinner(this).apply {
                    adapter = ArrayAdapter(this@ReportActivity, android.R.layout.simple_spinner_dropdown_item, entries)
                    minimumHeight = dp(64)
                    setPadding(dp(10), 0, dp(14), 0)
                })
            }
            toggle != null -> {
                val control = Switch(this).apply {
                    isClickable = false
                    isFocusable = false
                    importantForAccessibility = View.IMPORTANT_FOR_ACCESSIBILITY_NO
                    isChecked = intent.getBooleanExtra("enabled", false)
                    setPadding(0, 0, dp(18), 0)
                }
                page.addView(row(toggle).apply {
                    addView(control)
                    setOnClickListener { control.toggle() }
                })
            }
            else -> for (key in listOf("first", "second", "third")) {
                page.addView(row(label(key) ?: return finish()))
                page.addView(View(this), -1, dp(3))
            }
        }
        label("summary")?.let { page.addView(text(it, 19, accent)) }
        label("body")?.let { page.addView(text(it, 16, dark)) }
        setContentView(page)
        val bars = WindowInsetsController.APPEARANCE_LIGHT_STATUS_BARS or
            WindowInsetsController.APPEARANCE_LIGHT_NAVIGATION_BARS
        window.insetsController?.setSystemBarsAppearance(bars, bars)
    }
}

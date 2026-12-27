package dev.descent.training

import android.app.Activity
import android.app.AlertDialog
import android.os.Bundle
import android.view.View
import android.widget.EditText
import android.widget.FrameLayout
import android.widget.TextView
import kotlin.math.roundToInt

/** Render a populated local form. No goal or expected action is sent to the app. */
class DialogActivity : Activity() {
    override fun onCreate(state: Bundle?) {
        super.onCreate(state)
        fun word(key: String) = intent.getStringExtra(key)
            ?.takeIf { it.matches(Regex("[A-Za-z][A-Za-z0-9_ ]{0,39}")) }

        val catalog = word("catalog") ?: return finish()
        val title = word("title") ?: return finish()
        val other = word("other") ?: return finish()
        val confirm = word("confirm") ?: return finish()
        val entry = word("entry") ?: return finish()
        val variant = intent.getIntExtra("variant", 0)
        val inset = (20 * resources.displayMetrics.density).roundToInt()
        setContentView(TextView(this).apply {
            text = catalog.replace('_', ' ')
            textSize = 24f
            setPadding(inset, 4 * inset, inset, inset)
        })
        val name = EditText(this).apply {
            isSingleLine = true
            showSoftInputOnFocus = false
            setText(entry)
            setSelection(entry.length)
            importantForAutofill = View.IMPORTANT_FOR_AUTOFILL_NO
        }
        val form = FrameLayout(this).apply {
            setPadding(inset, inset / 2, inset, inset / 2)
            addView(name)
        }
        val dialog = AlertDialog.Builder(this)
            .setTitle(title.replace('_', ' '))
            .setView(form)
            .setNegativeButton(android.R.string.cancel, null)
            .setNeutralButton(if (variant == 0) other else confirm, null)
            .setPositiveButton(if (variant == 0) confirm else other, null)
            .setOnDismissListener { finish() }
            .show()
        name.requestFocus()
        dialog.window?.setWindowAnimations(0)
    }
}

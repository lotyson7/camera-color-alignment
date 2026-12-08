package com.aiisp.coloralign

import android.graphics.Bitmap

object NativeColorAligner {
    init {
        System.loadLibrary("coloralign")
    }

    external fun alignTeleToMainNative(teleBitmap: Bitmap, mainRefBitmap: Bitmap): String
}

package com.aiisp.coloralign

import android.Manifest
import android.content.ContentValues
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.ImageFormat
import android.graphics.SurfaceTexture
import android.hardware.camera2.*
import android.media.ImageReader
import android.os.Build
import android.os.Bundle
import android.os.Environment
import android.os.Handler
import android.os.HandlerThread
import android.provider.MediaStore
import android.view.Surface
import android.view.TextureView
import android.widget.Button
import android.widget.TextView
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.OutputStream

class MainActivity : AppCompatActivity() {

    private lateinit var previewView: TextureView
    private lateinit var statusText: TextView
    private lateinit var btnZoom: Button
    private lateinit var btnCapture: Button

    private var cameraDevice: CameraDevice? = null
    private var captureSession: CameraCaptureSession? = null
    private var previewRequestBuilder: CaptureRequest.Builder? = null
    private var imageReader: ImageReader? = null

    private var bgThread: HandlerThread? = null
    private var bgHandler: Handler? = null

    private var isTeleMode = false
    private var mainRefThumb: Bitmap? = null
    private var mainCamId: String? = null
    private var teleCamId: String? = null
    @Volatile private var pendingTeleBytes: ByteArray? = null
    @Volatile private var autoCaptureMainRef = false
    private var currentSensorOrientation = 90
    @Volatile private var lastActivePhysicalId: String = "-"
    @Volatile private var lastFocalMm: Float = 0f

    private val permLauncher = registerForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { granted ->
        if (granted) startCameraIfReady()
        else Toast.makeText(this, "需要相机权限", Toast.LENGTH_SHORT).show()
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        previewView = findViewById(R.id.previewView)
        statusText = findViewById(R.id.statusText)
        btnZoom = findViewById(R.id.btnZoom)
        btnCapture = findViewById(R.id.btnCapture)

        btnZoom.setOnClickListener { toggleZoom() }
        btnCapture.setOnClickListener { takePicture() }

        previewView.surfaceTextureListener = object : TextureView.SurfaceTextureListener {
            override fun onSurfaceTextureAvailable(st: SurfaceTexture, w: Int, h: Int) {
                // Fix 3:4 portrait aspect ratio so preview is never stretched
                val targetH = (w * 4) / 3
                if (kotlin.math.abs(h - targetH) > 8) {
                    previewView.layoutParams = (previewView.layoutParams as android.widget.FrameLayout.LayoutParams).apply {
                        width = w
                        height = targetH
                        gravity = android.view.Gravity.CENTER
                    }
                }
                startCameraIfReady()
            }
            override fun onSurfaceTextureSizeChanged(st: SurfaceTexture, w: Int, h: Int) {}
            override fun onSurfaceTextureDestroyed(st: SurfaceTexture): Boolean = true
            override fun onSurfaceTextureUpdated(st: SurfaceTexture) {}
        }
    }

    override fun onResume() {
        super.onResume()
        bgThread = HandlerThread("CamBg").also { it.start() }
        bgHandler = Handler(bgThread!!.looper)
        if (previewView.isAvailable) startCameraIfReady()
    }

    override fun onPause() {
        captureSession?.close()
        cameraDevice?.close()
        imageReader?.close()
        bgThread?.quitSafely()
        super.onPause()
    }

    private fun resolveBackCameras(manager: CameraManager) {
        if (mainCamId != null) return
        var bestMainId: String? = null
        var bestMainFocal = Float.MAX_VALUE
        var bestTeleId: String? = null
        var bestTeleFocal = 0f

        for (id in manager.cameraIdList) {
            val chars = manager.getCameraCharacteristics(id)
            if (chars.get(CameraCharacteristics.LENS_FACING) != CameraCharacteristics.LENS_FACING_BACK) continue
            val focals = chars.get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS) ?: continue
            val f = focals.maxOrNull() ?: continue
            if (f < bestMainFocal) {
                bestMainFocal = f
                bestMainId = id
            }
            if (f > bestTeleFocal) {
                bestTeleFocal = f
                bestTeleId = id
            }
        }
        mainCamId = bestMainId ?: manager.cameraIdList.firstOrNull()
        teleCamId = if (bestTeleId != null && bestTeleId != mainCamId && bestTeleFocal > bestMainFocal * 1.8f) {
            bestTeleId
        } else {
            null
        }
    }

    private fun startCameraIfReady() {
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA)
            != PackageManager.PERMISSION_GRANTED
        ) {
            permLauncher.launch(Manifest.permission.CAMERA)
            return
        }
        val manager = getSystemService(CAMERA_SERVICE) as CameraManager
        resolveBackCameras(manager)
        val camId = (if (isTeleMode && teleCamId != null) teleCamId else mainCamId) ?: return
        val chars = manager.getCameraCharacteristics(camId)
        currentSensorOrientation = chars.get(CameraCharacteristics.SENSOR_ORIENTATION) ?: 90

        val map = chars.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP)
        val jpegSizes = map?.getOutputSizes(ImageFormat.JPEG)
        val bestSize = jpegSizes
            ?.filter { kotlin.math.abs(it.width.toFloat() / it.height - 4f / 3f) < 0.05f }
            ?.maxByOrNull { it.width * it.height }
            ?: android.util.Size(1920, 1440)

        imageReader?.close()
        imageReader = ImageReader.newInstance(bestSize.width, bestSize.height, ImageFormat.JPEG, 2).apply {
            setOnImageAvailableListener({ reader ->
                val img = reader.acquireLatestImage() ?: return@setOnImageAvailableListener
                val buf = img.planes[0].buffer
                val bytes = ByteArray(buf.remaining())
                buf.get(bytes)
                img.close()
                processCapturedJpeg(bytes)
            }, bgHandler)
        }

        try {
            manager.openCamera(camId, object : CameraDevice.StateCallback() {
                override fun onOpened(cam: CameraDevice) {
                    cameraDevice = cam
                    createPreviewSession()
                }
                override fun onDisconnected(cam: CameraDevice) { cam.close() }
                override fun onError(cam: CameraDevice, err: Int) { cam.close() }
            }, bgHandler)
        } catch (_: SecurityException) {}
    }

    private fun createPreviewSession() {
        val cam = cameraDevice ?: return
        val st = previewView.surfaceTexture ?: return
        st.setDefaultBufferSize(1280, 960)
        val previewSurface = Surface(st)
        val readerSurface = imageReader!!.surface

        previewRequestBuilder = cam.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW).apply {
            addTarget(previewSurface)
            applyZoomToBuilder(this)
        }

        cam.createCaptureSession(
            listOf(previewSurface, readerSurface),
            object : CameraCaptureSession.StateCallback() {
                override fun onConfigured(session: CameraCaptureSession) {
                    captureSession = session
                    if (autoCaptureMainRef && !isTeleMode) {
                        autoCaptureMainRef = false
                        previewView.postDelayed({
                            captureMainCenterThumb()
                            val teleBytes = pendingTeleBytes
                            pendingTeleBytes = null
                            isTeleMode = true
                            captureSession?.close()
                            captureSession = null
                            startCameraIfReady()
                            if (teleBytes != null) {
                                processTeleAndSave(teleBytes, true)
                            }
                        }, 350)
                    }
                    val cb = object : CameraCaptureSession.CaptureCallback() {
                        override fun onCaptureCompleted(
                            s: CameraCaptureSession,
                            req: CaptureRequest,
                            res: TotalCaptureResult
                        ) {
                            val pid = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                                res.get(CaptureResult.LOGICAL_MULTI_CAMERA_ACTIVE_PHYSICAL_ID) ?: "-"
                            } else "-"
                            val fl = res.get(CaptureResult.LENS_FOCAL_LENGTH) ?: 0f
                            if (pid != lastActivePhysicalId || kotlin.math.abs(fl - lastFocalMm) > 0.1f) {
                                lastActivePhysicalId = pid
                                lastFocalMm = fl
                                val zoomTag = if (isTeleMode) "3.5x" else "1x"
                                val refTag = if (isTeleMode && mainRefThumb != null) " | 已锁参考" else ""
                                runOnUiThread {
                                    statusText.text = "$zoomTag | 物理ID:$pid | ${"%.1f".format(fl)}mm$refTag"
                                }
                            }
                        }
                    }
                    session.setRepeatingRequest(previewRequestBuilder!!.build(), cb, bgHandler)
                }
                override fun onConfigureFailed(session: CameraCaptureSession) {}
            },
            bgHandler
        )
    }

    private fun toggleZoom() {
        if (!isTeleMode) {
            captureMainCenterThumb()
        }
        isTeleMode = !isTeleMode
        btnZoom.text = if (isTeleMode) "切回 1x 主摄" else "切到 3.5x 长焦"
        val modeTag = if (teleCamId != null) "物理长焦" else "逻辑变焦"
        statusText.text = if (isTeleMode) {
            if (mainRefThumb != null) "3.5x $modeTag (已锁定主摄参考)" else "3.5x $modeTag (无主摄参考)"
        } else {
            "1x 主摄"
        }
        if (teleCamId != null) {
            captureSession?.close()
            captureSession = null
            cameraDevice?.close()
            cameraDevice = null
            startCameraIfReady()
        } else {
            previewRequestBuilder?.let {
                applyZoomToBuilder(it)
                captureSession?.setRepeatingRequest(it.build(), null, bgHandler)
            }
        }
    }

    private fun captureMainCenterThumb() {
        val full = previewView.bitmap ?: return
        val cropW = (full.width / 3.5f).toInt().coerceAtLeast(64)
        val cropH = (full.height / 3.5f).toInt().coerceAtLeast(64)
        val x0 = (full.width - cropW) / 2
        val y0 = (full.height - cropH) / 2
        val cropped = Bitmap.createBitmap(full, x0, y0, cropW, cropH)
        mainRefThumb = Bitmap.createScaledBitmap(cropped, 320, (320 * cropH) / cropW, true)
        full.recycle()
        cropped.recycle()
    }

    private fun applyZoomToBuilder(builder: CaptureRequest.Builder) {
        builder.set(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_PICTURE)
        builder.set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_ON)
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R && teleCamId == null) {
            builder.set(CaptureRequest.CONTROL_ZOOM_RATIO, if (isTeleMode) 3.5f else 1.0f)
        }
    }

    private fun takePicture() {
        val cam = cameraDevice ?: return
        val session = captureSession ?: return
        val readerSurface = imageReader?.surface ?: return
        if (!isTeleMode) captureMainCenterThumb()

        val capBuilder = cam.createCaptureRequest(CameraDevice.TEMPLATE_STILL_CAPTURE).apply {
            addTarget(readerSurface)
            applyZoomToBuilder(this)
        }
        session.capture(capBuilder.build(), null, bgHandler)
    }

    private fun processCapturedJpeg(bytes: ByteArray) {
        if (isTeleMode && teleCamId != null && pendingTeleBytes == null) {
            pendingTeleBytes = bytes
            autoCaptureMainRef = true
            runOnUiThread {
                statusText.text = "正在抓取当前视角主摄参考..."
                isTeleMode = false
                captureSession?.close()
                captureSession = null
                startCameraIfReady()
            }
            return
        }
        processTeleAndSave(bytes, isTeleMode)
    }

    private fun processTeleAndSave(bytes: ByteArray, alignWithMain: Boolean) {
        CoroutineScope(Dispatchers.Default).launch {
            val opts = BitmapFactory.Options().apply {
                inMutable = true
                inPreferredConfig = Bitmap.Config.ARGB_8888
            }
            val rawBmp = BitmapFactory.decodeByteArray(bytes, 0, bytes.size, opts) ?: return@launch
            val bmp = if (currentSensorOrientation != 0) {
                val matrix = android.graphics.Matrix().apply { postRotate(currentSensorOrientation.toFloat()) }
                val rot = Bitmap.createBitmap(rawBmp, 0, 0, rawBmp.width, rawBmp.height, matrix, true)
                rawBmp.recycle()
                if (rot.isMutable) rot else rot.copy(Bitmap.Config.ARGB_8888, true).also { rot.recycle() }
            } else {
                rawBmp
            }
            val ref = mainRefThumb
            val msg = if (alignWithMain && ref != null) {
                NativeColorAligner.alignTeleToMainNative(bmp, ref)
            } else {
                "1x 主摄原图已保存"
            }
            saveToGallery(bmp)
            bmp.recycle()
            withContext(Dispatchers.Main) {
                statusText.text = msg
                Toast.makeText(this@MainActivity, msg, Toast.LENGTH_SHORT).show()
            }
        }
    }

    private fun saveToGallery(bmp: Bitmap) {
        val values = ContentValues().apply {
            put(MediaStore.Images.Media.DISPLAY_NAME, "ColorAlign_${System.currentTimeMillis()}.jpg")
            put(MediaStore.Images.Media.MIME_TYPE, "image/jpeg")
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                put(MediaStore.Images.Media.RELATIVE_PATH, "${Environment.DIRECTORY_PICTURES}/ColorAlign")
            }
        }
        val uri = contentResolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values) ?: return
        contentResolver.openOutputStream(uri)?.use { out: OutputStream ->
            bmp.compress(Bitmap.CompressFormat.JPEG, 98, out)
        }
        try {
            contentResolver.openFileDescriptor(uri, "rw")?.use { pfd ->
                val exif = androidx.exifinterface.media.ExifInterface(pfd.fileDescriptor)
                exif.setAttribute(androidx.exifinterface.media.ExifInterface.TAG_MAKE, Build.MANUFACTURER)
                exif.setAttribute(androidx.exifinterface.media.ExifInterface.TAG_MODEL, Build.MODEL)
                val eq35 = if (isTeleMode) "85" else "24"
                exif.setAttribute(androidx.exifinterface.media.ExifInterface.TAG_FOCAL_LENGTH_IN_35MM_FILM, eq35)
                if (lastFocalMm > 0f) {
                    exif.setAttribute(androidx.exifinterface.media.ExifInterface.TAG_FOCAL_LENGTH, "${(lastFocalMm * 100).toInt()}/100")
                }
                exif.saveAttributes()
            }
        } catch (_: Exception) {}
    }
}

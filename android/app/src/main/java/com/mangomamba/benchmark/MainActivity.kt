package com.mangomamba.benchmark

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.Manifest
import android.app.Dialog
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.RectF
import android.graphics.drawable.ColorDrawable
import android.net.Uri
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.util.Log
import android.view.Surface
import android.view.View
import android.view.Window
import android.view.WindowManager
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.TextView
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageCapture
import androidx.camera.core.ImageCaptureException
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import androidx.exifinterface.media.ExifInterface
import androidx.lifecycle.lifecycleScope
import com.google.android.material.appbar.MaterialToolbar
import com.google.android.material.button.MaterialButton
import com.google.android.material.dialog.MaterialAlertDialogBuilder
import com.google.android.material.progressindicator.LinearProgressIndicator
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import org.json.JSONObject
import java.io.File
import java.nio.FloatBuffer
import java.util.Locale
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.roundToLong

class MainActivity : AppCompatActivity() {

    private val testImageExtra = "test_image_path"
    private val testBatchManifestExtra = "test_batch_manifest_path"
    private val captureIntervalMs = 800L
    private val expectedModelLabels = listOf(
        "Anthracnose",
        "Dieback",
        "Gall_Midge",
        "Healthy",
        "Powdery_Mildew",
        "Red_Rust",
        "Sooty_Mold"
    )
    private lateinit var cameraPreview: PreviewView
    private lateinit var cameraScreen: View
    private lateinit var informationScreen: LinearLayout
    private lateinit var diseaseBrowserScreen: LinearLayout
    private lateinit var statusText: TextView
    private lateinit var inferenceProgress: LinearProgressIndicator
    private lateinit var resultImage: ImageView
    private lateinit var resultPlaceholderIcon: ImageView
    private lateinit var resultName: TextView
    private lateinit var resultConfidence: TextView
    private lateinit var resultMessage: TextView
    private lateinit var captureButton: MaterialButton
    private lateinit var pickImageButton: MaterialButton
    private lateinit var continuousButton: MaterialButton
    private lateinit var informationButton: MaterialButton
    private lateinit var allDiseasesButton: MaterialButton
    private lateinit var camToggleButton: MaterialButton
    private lateinit var modelButton: MaterialButton
    private lateinit var informationSubtitle: TextView
    private lateinit var informationEnglishName: TextView
    private lateinit var diseaseGuideImage: ImageView
    private lateinit var diseaseImageGallery: LinearLayout
    private lateinit var diseaseListContainer: LinearLayout
    private lateinit var symptomsText: TextView
    private lateinit var preventionText: TextView
    private lateinit var referenceButton: MaterialButton
    private lateinit var referenceButtonSecondary: MaterialButton

    private val mainHandler = Handler(Looper.getMainLooper())
    private var imageCapture: ImageCapture? = null
    private var isCaptureOrInferenceRunning = false
    private var continuousCaptureEnabled = false
    private var latestPrediction: Prediction? = null
    private var latestCaptured: CapturedPrediction? = null
    private var camDialog: Dialog? = null
    private var detailReturnsToBrowser = false

    private var selectedModel = InferenceModel.MANGO_MAMBA
    private val continuousRunnable = object : Runnable {
        override fun run() {
            if (!continuousCaptureEnabled) return
            if (!isCaptureOrInferenceRunning) capturePhoto()
            mainHandler.postDelayed(this, captureIntervalMs)
        }
    }

    private val cameraPermissionLauncher = registerForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { granted ->
        if (granted) {
            startCamera()
        } else {
            setStatus(getString(R.string.camera_permission_needed))
        }
    }

    private val galleryPickerLauncher = registerForActivityResult(
        ActivityResultContracts.GetContent()
    ) { uri ->
        uri?.let(::classifyGalleryImage)
    }

    companion object {
        private val runtimes = mutableMapOf<InferenceModel, ModelRuntime>()
        private val detailedCamSessions = mutableMapOf<InferenceModel, OrtSession>()
        private val sessionLock = Any()
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)
        bindViews()
        val savedModel = getPreferences(MODE_PRIVATE).getString("inference_model", null)
        selectedModel = InferenceModel.entries.firstOrNull { it.name == savedModel } ?: InferenceModel.MANGO_MAMBA
        updateModelButton()
        bindActions()
        requestCameraWhenNeeded()
        handleTestImageIntent(intent)
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        setIntent(intent)
        handleTestImageIntent(intent)
    }

    override fun onPause() {
        super.onPause()
        stopContinuousCapture()
    }

    override fun onDestroy() {
        mainHandler.removeCallbacks(continuousRunnable)
        discardCapturedPhoto()
        super.onDestroy()
    }

    @Deprecated("Back navigation for the embedded information screen")
    override fun onBackPressed() {
        when {
            informationScreen.visibility == View.VISIBLE && detailReturnsToBrowser -> showDiseaseBrowser()
            informationScreen.visibility == View.VISIBLE -> showCameraScreen()
            diseaseBrowserScreen.visibility == View.VISIBLE -> showCameraScreen()
            else -> super.onBackPressed()
        }
    }

    private fun bindViews() {
        cameraPreview = findViewById(R.id.cameraPreview)
        cameraScreen = findViewById(R.id.cameraScreen)
        informationScreen = findViewById(R.id.informationScreen)
        diseaseBrowserScreen = findViewById(R.id.diseaseBrowserScreen)
        statusText = findViewById(R.id.statusText)
        inferenceProgress = findViewById(R.id.inferenceProgress)
        resultImage = findViewById(R.id.resultImage)
        resultPlaceholderIcon = findViewById(R.id.resultPlaceholderIcon)
        resultName = findViewById(R.id.resultName)
        resultConfidence = findViewById(R.id.resultConfidence)
        resultMessage = findViewById(R.id.resultMessage)
        captureButton = findViewById(R.id.captureButton)
        pickImageButton = findViewById(R.id.pickImageButton)
        continuousButton = findViewById(R.id.continuousButton)
        informationButton = findViewById(R.id.informationButton)
        allDiseasesButton = findViewById(R.id.allDiseasesButton)
        camToggleButton = findViewById(R.id.camToggleButton)
        modelButton = findViewById(R.id.modelButton)
        informationSubtitle = findViewById(R.id.informationSubtitle)
        informationEnglishName = findViewById(R.id.informationEnglishName)
        diseaseGuideImage = findViewById(R.id.diseaseGuideImage)
        diseaseImageGallery = findViewById(R.id.diseaseImageGallery)
        diseaseListContainer = findViewById(R.id.diseaseListContainer)
        symptomsText = findViewById(R.id.symptomsText)
        preventionText = findViewById(R.id.preventionText)
        referenceButton = findViewById(R.id.referenceButton)
        referenceButtonSecondary = findViewById(R.id.referenceButtonSecondary)
    }

    private fun bindActions() {
        captureButton.setOnClickListener { capturePhoto() }
        pickImageButton.setOnClickListener { galleryPickerLauncher.launch("image/*") }
        continuousButton.setOnClickListener {
            if (continuousCaptureEnabled) stopContinuousCapture() else startContinuousCapture()
        }
        informationButton.setOnClickListener { latestPrediction?.let { showInformation(it) } }
        allDiseasesButton.setOnClickListener { showDiseaseBrowser() }
        camToggleButton.setOnClickListener { showCamDialog() }
        modelButton.setOnClickListener { showModelPicker() }
        findViewById<MaterialToolbar>(R.id.informationTopAppBar)
            .setNavigationOnClickListener { onBackPressed() }
        findViewById<MaterialToolbar>(R.id.diseaseBrowserTopAppBar)
            .setNavigationOnClickListener { showCameraScreen() }
        populateDiseaseBrowser()
    }

    private fun updateModelButton() {
        modelButton.text = getString(R.string.selected_model, getString(selectedModel.label))
    }

    private fun showModelPicker() {
        // Keep automatic capture from changing the result while the picker is open.
        stopContinuousCapture()
        val models = InferenceModel.entries
        val labels = models.map { getString(it.label) }.toTypedArray()
        MaterialAlertDialogBuilder(this)
            .setTitle(R.string.choose_model)
            .setSingleChoiceItems(labels, selectedModel.ordinal) { dialog, index ->
                val model = models[index]
                if (model != selectedModel) {
                    selectedModel = model
                    getPreferences(MODE_PRIVATE).edit().putString("inference_model", model.name).apply()
                    updateModelButton()
                    clearPrediction()
                }
                dialog.dismiss()
            }
            .setNegativeButton(android.R.string.cancel, null)
            .show()
    }

    private fun requestCameraWhenNeeded() {
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) {
            startCamera()
        } else {
            cameraPermissionLauncher.launch(Manifest.permission.CAMERA)
        }
    }

    private fun startCamera() {
        val cameraProviderFuture = ProcessCameraProvider.getInstance(this)
        cameraProviderFuture.addListener({
            runCatching {
                val cameraProvider = cameraProviderFuture.get()
                val preview = Preview.Builder().build().also {
                    it.setSurfaceProvider(cameraPreview.surfaceProvider)
                }
                imageCapture = ImageCapture.Builder()
                    .setCaptureMode(ImageCapture.CAPTURE_MODE_MINIMIZE_LATENCY)
                    .setTargetRotation(cameraPreview.display?.rotation ?: Surface.ROTATION_0)
                    .build()
                cameraProvider.unbindAll()
                cameraProvider.bindToLifecycle(
                    this,
                    CameraSelector.DEFAULT_BACK_CAMERA,
                    preview,
                    imageCapture
                )
                setStatus(getString(R.string.camera_ready))
            }.onFailure {
                imageCapture = null
                setStatus(getString(R.string.camera_unavailable))
            }
        }, ContextCompat.getMainExecutor(this))
    }

    private fun startContinuousCapture() {
        if (imageCapture == null) {
            setStatus(getString(R.string.camera_unavailable))
            return
        }
        continuousCaptureEnabled = true
        captureButton.isEnabled = false
        continuousButton.text = getString(R.string.stop_capture)
        setStatus(getString(R.string.continuous_status))
        mainHandler.removeCallbacks(continuousRunnable)
        mainHandler.post(continuousRunnable)
    }

    private fun stopContinuousCapture() {
        if (!continuousCaptureEnabled) return
        continuousCaptureEnabled = false
        mainHandler.removeCallbacks(continuousRunnable)
        captureButton.isEnabled = true
        continuousButton.text = getString(R.string.capture_continuous)
        if (!isCaptureOrInferenceRunning) setStatus(getString(R.string.camera_ready))
    }

    private fun capturePhoto() {
        val capture = imageCapture ?: run {
            setStatus(getString(R.string.camera_unavailable))
            return
        }
        if (isCaptureOrInferenceRunning) return

        isCaptureOrInferenceRunning = true
        showInferenceProgress(true)
        if (!continuousCaptureEnabled) setStatus(getString(R.string.analysing))
        val outputFile = File(cacheDir, "mango_capture_${System.currentTimeMillis()}.jpg")
        val outputOptions = ImageCapture.OutputFileOptions.Builder(outputFile).build()
        capture.takePicture(
            outputOptions,
            ContextCompat.getMainExecutor(this),
            object : ImageCapture.OnImageSavedCallback {
                override fun onImageSaved(outputFileResults: ImageCapture.OutputFileResults) {
                    classifyCapturedFile(outputFile)
                }

                override fun onError(exception: ImageCaptureException) {
                    isCaptureOrInferenceRunning = false
                    showInferenceProgress(false)
                    if (!continuousCaptureEnabled) setStatus(getString(R.string.camera_unavailable))
                }
            }
        )
    }

    private fun classifyGalleryImage(uri: Uri) {
        if (isCaptureOrInferenceRunning) return
        val imageFile = File(cacheDir, "mango_album_${System.currentTimeMillis()}.jpg")
        runCatching {
            contentResolver.openInputStream(uri)?.use { input ->
                imageFile.outputStream().use { output -> input.copyTo(output) }
            } ?: error("Không đọc được ảnh đã chọn")
        }.onSuccess {
            classifyCapturedFile(imageFile)
        }.onFailure {
            imageFile.delete()
            setStatus(getString(R.string.image_unavailable))
        }
    }

    private fun handleTestImageIntent(intent: Intent?) {
        if (isCaptureOrInferenceRunning || intent == null) return
        intent.getStringExtra(testBatchManifestExtra)
            ?.takeIf { it.isNotBlank() }
            ?.let { runBatchInference(File(it), intent.getBooleanExtra("test_batch_model_file", false)) }
            ?: intent.getStringExtra(testImageExtra)
            ?.takeIf { it.isNotBlank() }
            ?.let { classifyCapturedFile(File(it), keepFile = true) }
    }

    private fun runBatchInference(manifestFile: File, modelSpecificFile: Boolean) {
        if (isCaptureOrInferenceRunning || !manifestFile.isFile) return
        val model = selectedModel
        val entries = manifestFile.readLines()
            .mapNotNull { line ->
                val fields = line.split('\t', limit = 2)
                val expectedLabel = fields.firstOrNull()?.removePrefix("\uFEFF")
                if (fields.size == 2 && expectedLabel != null && expectedLabel in expectedModelLabels && File(fields[1]).isFile) {
                    BatchEntry(expectedLabel, File(fields[1]))
                } else {
                    null
                }
            }
        if (entries.isEmpty()) return

        stopContinuousCapture()
        isCaptureOrInferenceRunning = true
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        showInferenceProgress(true)
        setStatus("Đang kiểm tra 0/${entries.size} ảnh")
        lifecycleScope.launch {
            try {
                val correct = withContext(Dispatchers.Default) {
                    val outputName = if (model == InferenceModel.MANGO_MAMBA && !modelSpecificFile) {
                        "vn_mangoleaf_batch_results.csv"
                    } else {
                        "vn_mangoleaf_${model.name.lowercase(Locale.ROOT)}_results.csv"
                    }
                    val outputDir = requireNotNull(getExternalFilesDir(null))
                    val outputFile = File(outputDir, outputName)
                    val temporaryFile = File(outputDir, "$outputName.tmp")
                    repeat(10) { index ->
                        ensureActive()
                        classifyFile(entries[index % entries.size].file, model, includeCam = false)
                    }
                    var matches = 0
                    temporaryFile.bufferedWriter().use { writer ->
                        writer.appendLine("expected,predicted,confidence,latency_ms,file_name")
                        entries.forEachIndexed { index, entry ->
                            ensureActive()
                            val prediction = classifyFile(entry.file, model, includeCam = false).prediction
                            if (prediction.modelLabel == entry.expectedLabel) matches++
                            writer.appendLine(
                                listOf(
                                    entry.expectedLabel,
                                    prediction.modelLabel,
                                    String.format(Locale.US, "%.6f", prediction.confidence),
                                    String.format(Locale.US, "%.2f", prediction.latencyMs),
                                    entry.file.name
                                ).joinToString(",")
                            )
                            if ((index + 1) % 25 == 0 && index + 1 < entries.size) {
                                withContext(Dispatchers.Main) { setStatus("Đang kiểm tra ${index + 1}/${entries.size} ảnh") }
                            }
                        }
                    }
                    check(temporaryFile.renameTo(outputFile)) { "Không lưu được kết quả kiểm tra" }
                    Log.i("MangoBenchmark", "model=${model.name} samples=${entries.size} correct=$matches file=${outputFile.path}")
                    matches
                }
                setStatus("Đã kiểm tra ${entries.size} ảnh, đúng $correct/${entries.size}. CSV đã lưu.")
            } catch (cancelled: CancellationException) {
                throw cancelled
            } catch (error: Exception) {
                Log.e("MangoBenchmark", "Batch inference failed for ${model.name}", error)
                setStatus(getString(R.string.inference_failed))
            } finally {
                isCaptureOrInferenceRunning = false
                window.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
                showInferenceProgress(false)
            }
        }
    }

    private fun classifyCapturedFile(file: File, keepFile: Boolean = false) {
        if (!file.exists()) {
            setStatus(getString(R.string.camera_unavailable))
            return
        }
        isCaptureOrInferenceRunning = true
        showInferenceProgress(true)
        val model = selectedModel
        lifecycleScope.launch {
            val result = withContext(Dispatchers.Default) {
                runCatching { classifyFile(file, model) }
            }
            isCaptureOrInferenceRunning = false
            showInferenceProgress(false)
            result.onSuccess { captured ->
                showPrediction(captured)
                if (!continuousCaptureEnabled) setStatus(getString(R.string.camera_ready))
            }.onFailure { error ->
                Log.e("MangoInference", "Inference failed for ${model.name}", error)
                setStatus(getString(R.string.inference_failed))
            }
            if (!keepFile) file.delete()
        }
    }

    private fun classifyFile(file: File, model: InferenceModel, includeCam: Boolean = true): CapturedPrediction {
        val runtime = getModelRuntime(model)
        val source = decodeBitmapWithOrientation(file)
        try {
            return classifyPreparedInput(bitmapToInput(source, runtime.spec), source, model, runtime, includeCam)
        } finally {
            source.recycle()
        }
    }

    private fun decodeBitmapWithOrientation(file: File): Bitmap {
        val original = BitmapFactory.decodeFile(file.absolutePath)
            ?: error("Không đọc được ảnh")
        val orientation = runCatching {
            ExifInterface(file).getAttributeInt(
                ExifInterface.TAG_ORIENTATION,
                ExifInterface.ORIENTATION_NORMAL
            )
        }.getOrDefault(ExifInterface.ORIENTATION_NORMAL)
        val matrix = Matrix().apply {
            when (orientation) {
                ExifInterface.ORIENTATION_ROTATE_90 -> postRotate(90f)
                ExifInterface.ORIENTATION_ROTATE_180 -> postRotate(180f)
                ExifInterface.ORIENTATION_ROTATE_270 -> postRotate(270f)
            }
        }
        if (matrix.isIdentity) return original
        return Bitmap.createBitmap(original, 0, 0, original.width, original.height, matrix, true)
            .also { original.recycle() }
    }

    private fun classifyPreparedInput(
        prepared: PreparedInput,
        source: Bitmap,
        model: InferenceModel,
        runtime: ModelRuntime,
        includeCam: Boolean
    ): CapturedPrediction {
        val spec = runtime.spec
        val env = OrtEnvironment.getEnvironment()
        OnnxTensor.createTensor(
            env,
            FloatBuffer.wrap(prepared.tensorData),
            longArrayOf(1, 3, spec.imageSize.toLong(), spec.imageSize.toLong())
        ).use { tensor ->
            val startedAt = System.nanoTime()
            runtime.session.run(mapOf(spec.inputName to tensor)).use { result ->
                val latencyMs = (System.nanoTime() - startedAt) / 1_000_000.0
                require(result.size() == 2) { "Model phải trả về logits và feature_map" }
                val logits = readLogits(result[0].value)
                require(logits.size == spec.classNames.size) { "Số lớp model không khớp manifest" }
                val probabilities = softmax(logits)
                val classIndex = probabilities.indices.maxByOrNull { probabilities[it] }!!
                val prediction = Prediction(
                    modelLabel = spec.classNames[classIndex],
                    confidence = probabilities[classIndex],
                    latencyMs = latencyMs
                )
                val photo = if (includeCam) {
                    val featureMap = readFeatureMap(result[1].value, spec)
                    val heatmap = createCamHeatmap(featureMap, spec.classifierWeights[classIndex], spec)
                    val scale = min(1f, 1600f / max(source.width, source.height))
                    val preview = if (scale < 1f) {
                        Bitmap.createScaledBitmap(
                            source, (source.width * scale).roundToInt().coerceAtLeast(1),
                            (source.height * scale).roundToInt().coerceAtLeast(1), true
                        )
                    } else {
                        source.copy(Bitmap.Config.ARGB_8888, false)
                    }
                    CapturedPhoto(
                        preview, heatmap, prepared.cropBounds,
                        detailedInput = prepared.tensorData.takeIf { model.detailedCamAsset != null }
                    )
                } else null
                return CapturedPrediction(model, prediction, photo)
            }
        }
    }

    private fun getModelRuntime(model: InferenceModel): ModelRuntime =
        synchronized(sessionLock) {
            runtimes.getOrPut(model) {
                ModelRuntime(loadModelSpec(model), openSession("${model.assetPrefix}.onnx"))
            }
        }

    private fun openSession(assetName: String): OrtSession {
        val modelBytes = assets.open(assetName).use { it.readBytes() }
        return OrtSession.SessionOptions().use { options ->
            options.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
            OrtEnvironment.getEnvironment().createSession(modelBytes, options)
        }
    }

    private fun detailedHeatmap(model: InferenceModel, image: FloatArray, classIndex: Int): Array<FloatArray> {
        val asset = requireNotNull(model.detailedCamAsset)
        val size = getModelRuntime(model).spec.imageSize.toLong()
        val session = synchronized(sessionLock) { detailedCamSessions.getOrPut(model) { openSession(asset) } }
        val env = OrtEnvironment.getEnvironment()
        val target = FloatArray(expectedModelLabels.size).apply { this[classIndex] = 1f }
        OnnxTensor.createTensor(env, FloatBuffer.wrap(image), longArrayOf(1, 3, size, size)).use { imageTensor ->
            OnnxTensor.createTensor(env, FloatBuffer.wrap(target), longArrayOf(1, target.size.toLong())).use { targetTensor ->
                session.run(mapOf("image" to imageTensor, "target" to targetTensor)).use { result ->
                    val batch = result[0].value as? Array<*> ?: error("Bản đồ CAM không hợp lệ")
                    val rows = batch.singleOrNull() as? Array<*> ?: error("Thiếu dữ liệu bản đồ CAM")
                    return Array(rows.size) { index ->
                        rows[index] as? FloatArray ?: error("Hàng dữ liệu CAM không hợp lệ")
                    }
                }
            }
        }
    }

    private fun loadModelSpec(model: InferenceModel): ModelSpec {
        val root = JSONObject(assets.open("${model.assetPrefix}_manifest.json").bufferedReader().use { it.readText() })
        val input = root.getJSONObject("input")
        val shape = input.getJSONArray("shape")
        val featureShape = root.getJSONObject("outputs").getJSONObject("feature_map").getJSONArray("shape")
        val classNames = root.getJSONArray("class_names").let { array ->
            List(array.length()) { index -> array.getString(index) }
        }
        require(classNames == expectedModelLabels) { "Manifest phải đúng thứ tự 7 lớp đã được app hỗ trợ" }
        val weights = root.getJSONObject("classifier").getJSONArray("weight").let { rows ->
            Array(rows.length()) { row ->
                rows.getJSONArray(row).let { values -> FloatArray(values.length()) { values.getDouble(it).toFloat() } }
            }
        }
        require(weights.size == classNames.size && weights.all { it.size == featureShape.getInt(1) })
        val mean = input.getJSONArray("mean")
        val std = input.getJSONArray("std")
        return ModelSpec(
            inputName = input.getString("name"),
            imageSize = shape.getInt(2),
            resizeShortSide = input.getInt("resize_shorter_side"),
            classNames = classNames,
            classifierWeights = weights,
            featureHeight = featureShape.getInt(2),
            featureWidth = featureShape.getInt(3),
            means = FloatArray(3) { mean.getDouble(it).toFloat() },
            stds = FloatArray(3) { std.getDouble(it).toFloat() }
        )
    }

    private fun bitmapToInput(bitmap: Bitmap, spec: ModelSpec): PreparedInput {
        val scale = spec.resizeShortSide.toFloat() / min(bitmap.width, bitmap.height)
        val resizedWidth = (bitmap.width * scale).roundToLong().toInt()
        val resizedHeight = (bitmap.height * scale).roundToLong().toInt()
        val resized = Bitmap.createScaledBitmap(bitmap, resizedWidth, resizedHeight, true)
        val size = spec.imageSize
        val left = (resizedWidth - size) / 2
        val top = (resizedHeight - size) / 2
        val plane = size * size
        val pixels = IntArray(plane)
        try {
            resized.getPixels(pixels, 0, size, left, top, size, size)
        } finally {
            if (resized !== bitmap) resized.recycle()
        }
        val tensor = FloatArray(3 * plane)
        for (index in pixels.indices) {
            val color = pixels[index]
            tensor[index] = (Color.red(color) / 255f - spec.means[0]) / spec.stds[0]
            tensor[plane + index] = (Color.green(color) / 255f - spec.means[1]) / spec.stds[1]
            tensor[2 * plane + index] = (Color.blue(color) / 255f - spec.means[2]) / spec.stds[2]
        }
        val cropBounds = RectF(
            left.toFloat() / resizedWidth, top.toFloat() / resizedHeight,
            (left + size).toFloat() / resizedWidth, (top + size).toFloat() / resizedHeight
        )
        return PreparedInput(tensor, cropBounds)
    }

    private fun readLogits(value: Any): FloatArray = when (value) {
        is FloatArray -> value
        is Array<*> -> value.firstOrNull() as? FloatArray ?: error("Logits model không hợp lệ")
        else -> error("Logits model không hỗ trợ")
    }

    private fun readFeatureMap(value: Any, spec: ModelSpec): Array<Array<FloatArray>> {
        val batch = value as? Array<*> ?: error("Feature map model không hợp lệ")
        val channels = batch.firstOrNull() as? Array<*> ?: error("Feature map thiếu batch")
        require(channels.size == spec.classifierWeights[0].size) { "Số kênh không khớp manifest" }
        return Array(channels.size) { channel ->
            val rows = channels[channel] as? Array<*> ?: error("Feature map thiếu hàng")
            require(rows.size == spec.featureHeight) { "Số hàng không khớp manifest" }
            Array(rows.size) { row ->
                val values = rows[row] as? FloatArray ?: error("Feature map thiếu giá trị")
                require(values.size == spec.featureWidth) { "Số cột không khớp manifest" }
                values
            }
        }
    }

    private fun createCamHeatmap(
        featureMap: Array<Array<FloatArray>>,
        weights: FloatArray,
        spec: ModelSpec
    ): Bitmap {
        val height = spec.featureHeight
        val width = spec.featureWidth
        val cam = FloatArray(height * width)
        for (channel in featureMap.indices) {
            for (y in 0 until height) for (x in 0 until width) {
                cam[y * width + x] += featureMap[channel][y][x] * weights[channel]
            }
        }
        return colorHeatmap(cam, width, height)
    }

    private fun colorHeatmap(cam: FloatArray, width: Int, height: Int): Bitmap {
        val maximum = cam.maxOrNull()?.coerceAtLeast(0f) ?: 0f
        val heatmap = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
        for (y in 0 until height) for (x in 0 until width) {
            val value = if (maximum > 0f) max(0f, cam[y * width + x]) / maximum else 0f
            val red = (255 * value).toInt()
            val green = (255 * (1f - kotlin.math.abs(2f * value - 1f))).toInt()
            heatmap.setPixel(x, y, Color.argb((150 * value).toInt(), red, green, 0))
        }
        return heatmap
    }

    private fun softmax(logits: FloatArray): FloatArray {
        val maxLogit = logits.maxOrNull() ?: 0f
        val exponentials = FloatArray(logits.size) { exp((logits[it] - maxLogit).toDouble()).toFloat() }
        val sum = exponentials.sum()
        return FloatArray(logits.size) { exponentials[it] / sum }
    }

    private fun showPrediction(captured: CapturedPrediction) {
        val photo = requireNotNull(captured.photo)
        discardCapturedPhoto()
        latestPrediction = captured.prediction
        latestCaptured = captured
        resultImage.setImageBitmap(photo.bitmap)
        resultImage.visibility = View.VISIBLE
        resultPlaceholderIcon.visibility = View.GONE
        resultName.text = displayName(captured.prediction.modelLabel)
        resultConfidence.text = String.format(Locale.getDefault(), "%.0f%%", captured.prediction.confidence * 100)
        resultConfidence.visibility = View.VISIBLE
        resultMessage.text = confidenceMessage(captured.prediction.confidence)
        informationButton.isEnabled = true
        camToggleButton.isEnabled = true
    }

    private fun discardCapturedPhoto() {
        camDialog?.dismiss()
        resultImage.setImageDrawable(null)
        latestCaptured?.photo?.let { photo ->
            photo.bitmap.recycle()
            photo.heatmap.recycle()
        }
        latestCaptured = null
    }

    private fun clearPrediction() {
        discardCapturedPhoto()
        latestPrediction = null
        resultImage.visibility = View.GONE
        resultPlaceholderIcon.visibility = View.VISIBLE
        resultName.setText(R.string.result_empty)
        resultConfidence.visibility = View.GONE
        resultMessage.text = ""
        informationButton.isEnabled = false
        camToggleButton.isEnabled = false
    }

    private fun overlayCam(photo: CapturedPhoto, heatmap: Bitmap): Bitmap {
        val overlay = photo.bitmap.copy(Bitmap.Config.ARGB_8888, true)
        val crop = photo.cropBounds
        val target = RectF(
            crop.left * overlay.width, crop.top * overlay.height,
            crop.right * overlay.width, crop.bottom * overlay.height
        )
        Canvas(overlay).drawBitmap(heatmap, null, target, Paint(Paint.FILTER_BITMAP_FLAG))
        return overlay
    }

    private fun showCamDialog() {
        if (camDialog != null) return
        val captured = latestCaptured ?: return
        val photo = captured.photo ?: return
        stopContinuousCapture()
        var overlay = overlayCam(photo, photo.heatmap)
        val dialog = Dialog(this)
        dialog.requestWindowFeature(Window.FEATURE_NO_TITLE)
        dialog.setContentView(R.layout.dialog_cam)
        dialog.setCanceledOnTouchOutside(true)
        val title = dialog.findViewById<TextView>(R.id.camTitle)
        val caption = dialog.findViewById<TextView>(R.id.camCaption)
        title.text = getString(R.string.cam_title, getString(captured.model.label))
        dialog.findViewById<MaterialButton>(R.id.closeCamButton).setOnClickListener { dialog.dismiss() }

        val image = dialog.findViewById<ImageView>(R.id.camImage)
        val content = findViewById<View>(android.R.id.content)
        val density = resources.displayMetrics.density
        val width = (content.width - (32 * density).roundToInt()).coerceAtMost((640 * density).roundToInt())
        val maxHeight = (content.height * 0.62f).roundToInt().coerceAtLeast(1)
        val imageWidth = (width - (32 * density).roundToInt()).coerceAtLeast(1)
        val imageHeight = (imageWidth.toFloat() * overlay.height / overlay.width).roundToInt()
        image.layoutParams = image.layoutParams.apply { height = imageHeight.coerceIn(1, maxHeight) }
        image.setImageBitmap(overlay)
        camDialog = dialog
        dialog.show()
        dialog.window?.apply {
            setBackgroundDrawable(ColorDrawable(Color.TRANSPARENT))
            setDimAmount(0.6f)
            setLayout(width, android.view.ViewGroup.LayoutParams.WRAP_CONTENT)
        }

        val detailJob = photo.detailedInput?.let { input ->
            caption.setText(R.string.cam_refining)
            lifecycleScope.launch {
                try {
                    val classIndex = expectedModelLabels.indexOf(captured.prediction.modelLabel)
                    val rows = withContext(Dispatchers.Default) { detailedHeatmap(captured.model, input, classIndex) }
                    if (camDialog !== dialog || !dialog.isShowing) return@launch
                    val mapWidth = rows.first().size
                    require(mapWidth > 0 && rows.all { row -> row.size == mapWidth && row.all(Float::isFinite) })
                    val values = FloatArray(mapWidth * rows.size)
                    rows.forEachIndexed { index, row -> row.copyInto(values, index * mapWidth) }
                    val detailed = colorHeatmap(values, mapWidth, rows.size)
                    val previous = overlay
                    overlay = overlayCam(photo, detailed)
                    detailed.recycle()
                    image.setImageBitmap(overlay)
                    previous.recycle()
                    title.text = getString(R.string.layercam_title, getString(captured.model.label))
                    caption.setText(R.string.cam_explanation)
                } catch (cancelled: CancellationException) {
                    throw cancelled
                } catch (error: Exception) {
                    Log.w("MangoCam", "Detailed CAM failed for ${captured.model.name}", error)
                    caption.setText(R.string.cam_basic_available)
                }
            }
        }
        dialog.setOnDismissListener {
            detailJob?.cancel()
            image.setImageDrawable(null)
            overlay.recycle()
            if (camDialog === dialog) camDialog = null
        }
    }

    private fun confidenceMessage(confidence: Float): String = when {
        confidence >= 0.8f -> getString(R.string.confidence_high)
        confidence >= 0.5f -> getString(R.string.confidence_medium)
        else -> getString(R.string.confidence_low)
    }

    private fun showInformation(prediction: Prediction) {
        showDiseaseDetail(prediction.modelLabel, returnToBrowser = false)
    }

    private fun showDiseaseDetail(modelLabel: String, returnToBrowser: Boolean) {
        stopContinuousCapture()
        detailReturnsToBrowser = returnToBrowser
        val content = factCheckedContentFor(modelLabel)
        informationSubtitle.text = displayName(modelLabel)
        informationEnglishName.text = content.englishName
        diseaseGuideImage.setImageResource(content.galleryImages.first())
        diseaseImageGallery.removeAllViews()
        val thumbnailSize = (96 * resources.displayMetrics.density).toInt()
        val thumbnailMargin = (8 * resources.displayMetrics.density).toInt()
        content.galleryImages.forEach { imageRes ->
            val thumbnail = ImageView(this).apply {
                layoutParams = LinearLayout.LayoutParams(thumbnailSize, thumbnailSize).apply {
                    marginEnd = thumbnailMargin
                }
                contentDescription = getString(R.string.gallery_title)
                scaleType = ImageView.ScaleType.CENTER_CROP
                setImageResource(imageRes)
                setOnClickListener { diseaseGuideImage.setImageResource(imageRes) }
            }
            diseaseImageGallery.addView(thumbnail)
        }
        symptomsText.text = content.symptoms
        preventionText.text = content.prevention
        bindReferenceButton(referenceButton, content.references.first())
        content.references.getOrNull(1)?.let { secondReference ->
            bindReferenceButton(referenceButtonSecondary, secondReference)
            referenceButtonSecondary.visibility = View.VISIBLE
        } ?: run {
            referenceButtonSecondary.visibility = View.GONE
        }
        cameraScreen.visibility = View.GONE
        diseaseBrowserScreen.visibility = View.GONE
        informationScreen.visibility = View.VISIBLE
    }

    private fun populateDiseaseBrowser() {
        diseaseListContainer.removeAllViews()
        expectedModelLabels.forEach { modelLabel ->
            val content = factCheckedContentFor(modelLabel)
            val button = MaterialButton(this).apply {
                layoutParams = LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.MATCH_PARENT,
                    LinearLayout.LayoutParams.WRAP_CONTENT
                ).apply { bottomMargin = (8 * resources.displayMetrics.density).toInt() }
                text = "${displayName(modelLabel)}\n${content.englishName}"
                textAlignment = View.TEXT_ALIGNMENT_TEXT_START
                isAllCaps = false
                setOnClickListener { showDiseaseDetail(modelLabel, returnToBrowser = true) }
            }
            diseaseListContainer.addView(button)
        }
    }

    private fun showDiseaseBrowser() {
        informationScreen.visibility = View.GONE
        cameraScreen.visibility = View.GONE
        diseaseBrowserScreen.visibility = View.VISIBLE
    }

    private fun showCameraScreen() {
        informationScreen.visibility = View.GONE
        diseaseBrowserScreen.visibility = View.GONE
        cameraScreen.visibility = View.VISIBLE
    }

    private fun bindReferenceButton(button: MaterialButton, reference: ReferenceLink) {
        button.text = reference.title
        button.setOnClickListener { openReference(reference.uri) }
    }

    private fun openReference(uri: Uri) {
        runCatching {
            startActivity(Intent(Intent.ACTION_VIEW, uri))
        }.onFailure {
            referenceButton.error = getString(R.string.camera_unavailable)
        }
    }

    private fun factCheckedContentFor(modelLabel: String): FactCheckedDiseaseContent = when (modelLabel) {
        "Anthracnose" -> FactCheckedDiseaseContent(
            englishName = "Anthracnose",
            guideImageRes = R.drawable.guide_anthracnose,
            galleryImages = intArrayOf(R.drawable.sample_anthracnose_1, R.drawable.sample_anthracnose_2, R.drawable.sample_anthracnose_3, R.drawable.sample_anthracnose_4, R.drawable.sample_anthracnose_5),
            symptoms = "• Đốm nâu đen thường xuất hiện trước trên lá non; vùng lá lành quanh vết có thể vàng.\n• Vết bệnh lớn dần, liên kết với nhau và làm phần lá bị cháy hoặc khô.\n• Cành non có thể có vết nâu đen hơi lõm và khô dần.\n• Bệnh dễ phát triển khi vườn ẩm, nhiều sương hoặc mưa kéo dài.",
            prevention = "• Thu gom và tiêu hủy lá, cành bệnh; dọn cỏ và tàn dư trong vườn.\n• Cắt tỉa cành vô hiệu để tán nhận ánh sáng và nhanh khô sau mưa.\n• Bón phân cân đối, tránh bón thừa đạm làm tán quá rậm.\n• Theo dõi sớm ở đợt lộc non, nụ và quả non; chỉ dùng thuốc nằm trong danh mục và theo nhãn.",
            references = listOf(
                ReferenceLink("Sở NN&MT Lai Châu", "https://sonnmt.laichau.gov.vn/tin-tuc-thong-ke/tang-cuong-phong-tru-sau-benh-hai-tren-cay-xoai.html"),
                ReferenceLink("Viện Cây ăn quả miền Nam", "https://sofri.org.vn/vi/quy-trinh-ky-thuat-tham-canh-tong-hop-cay-xoai-cho-cac-tinh-nam-bo.html")
            )
        )
        "Dieback" -> FactCheckedDiseaseContent(
            englishName = "Dieback",
            guideImageRes = R.drawable.guide_dieback,
            galleryImages = intArrayOf(R.drawable.sample_dieback_1, R.drawable.sample_dieback_2, R.drawable.sample_dieback_3, R.drawable.sample_dieback_4, R.drawable.sample_dieback_5),
            symptoms = "• Đọt hoặc cành non có vết sậm màu, sau đó khô dần từ phần ngọn.\n• Lá trên cành bị hại chuyển nâu, có thể cuốn mép và rụng sớm.\n• Vết hại có thể lan xuống cành; cành nặng bị nhăn hoặc chết khô.\n• Cần phân biệt với khô cành do thiếu nước hay tổn thương cơ giới bằng cách theo dõi vết mới.",
            prevention = "• Dùng giống, cành ghép khỏe và vệ sinh dao kéo trước, sau khi cắt tỉa.\n• Cắt bỏ phần cành bệnh vào lúc khô ráo, thu gom và tiêu hủy ngoài vườn.\n• Giữ đất thoát nước, tránh để vùng rễ ngập úng kéo dài.\n• Bón phân cân đối và theo dõi sớm các đọt mới để xử lý ổ bệnh nhỏ.",
            references = listOf(
                ReferenceLink("Nông nghiệp AVN", "https://nongnghiepavn.com/phong-tru-benh-kho-dot-thoi-trai-tren-cay-xoai/"),
                ReferenceLink("Cổng TTĐT Tiền Giang", "https://tiengiang.gov.vn/hoi-dap/-/qa/3?_questionmvcportletcontentdgaction_WAR_Iportal_Hoi_Dap_Manageportlet_cur=30")
            )
        )
        "Gall_Midge" -> FactCheckedDiseaseContent(
            englishName = "Gall Midge",
            guideImageRes = R.drawable.guide_gall_midge,
            galleryImages = intArrayOf(R.drawable.sample_gall_midge_1, R.drawable.sample_gall_midge_2, R.drawable.sample_gall_midge_3, R.drawable.sample_gall_midge_4, R.drawable.sample_gall_midge_5),
            symptoms = "• Trên lá có thể thấy nốt u hoặc mụn, phần mô lá sưng phồng.\n• Lá non bị hại nặng dễ vàng, biến dạng hoặc phát triển không đều.\n• Cần kiểm tra kỹ đợt lá non vì đây là giai đoạn dễ nhìn thấy dấu hiệu nhất.\n• Tổn thương tương tự có thể xuất hiện ở chồi, hoa hoặc quả non.",
            prevention = "• Cắt tỉa tạo tán thông thoáng để dễ quan sát đợt lộc non.\n• Điều khiển cây ra đọt tập trung, tránh nhiều đợt lá non chồng chéo khó quản lý.\n• Theo dõi thường xuyên ngay khi lá non mới mở; loại bỏ bộ phận hại nặng.\n• Khi cần dùng biện pháp bảo vệ thực vật, chọn sản phẩm được phép cho cây xoài và theo đúng nhãn.",
            references = listOf(
                ReferenceLink("Viện Cây ăn quả miền Nam", "https://sofri.org.vn/vi/tin-tuc/quy-trinh-khoa-hoc-cong-nghe/quy-trinh-ky-thuat-tham-canh-tong-hop-cay-xoai-cho-cac-tinh-nam-bo-745.html?download=2&id=0"),
                ReferenceLink("Cẩm Nang Nhà Nông", "https://camnangnhanong.com/trong-trot/cay-an-qua/la-xoai-bi-noi-mun-la-bi-benh-gi.html")
            )
        )
        "Healthy" -> FactCheckedDiseaseContent(
            englishName = "Healthy leaf",
            guideImageRes = R.drawable.guide_healthy,
            galleryImages = intArrayOf(R.drawable.sample_healthy_1, R.drawable.sample_healthy_2, R.drawable.sample_healthy_3, R.drawable.sample_healthy_4, R.drawable.sample_healthy_5),
            symptoms = "• Ảnh hiện tại không có dấu hiệu nổi bật của sáu nhóm bệnh còn lại trong model.\n• Lá khỏe thường có màu tương đối đồng đều, không có lớp phấn trắng hay mảng muội đen.\n• Không nên coi kết quả này là chẩn đoán toàn bộ cây vì ảnh chỉ phản ánh phần lá đã chụp.\n• Chụp lại khi lá xuất hiện đốm, mốc, mụn hoặc biến dạng mới.",
            prevention = "• Giữ tán cây thông thoáng và dọn lá, cành già sau thu hoạch.\n• Theo dõi lá non, mặt dưới lá và các côn trùng chích hút định kỳ.\n• Bón phân, tưới và thoát nước phù hợp với điều kiện vườn.\n• Tiếp tục ghi nhận ảnh ở cùng vị trí để phát hiện thay đổi sớm.",
            references = listOf(ReferenceLink("Viện Cây ăn quả miền Nam", "https://sofri.org.vn/vi/quy-trinh-ky-thuat-tham-canh-tong-hop-cay-xoai-cho-cac-tinh-nam-bo.html"))
        )
        "Powdery_Mildew" -> FactCheckedDiseaseContent(
            englishName = "Powdery Mildew",
            guideImageRes = R.drawable.guide_powdery_mildew,
            galleryImages = intArrayOf(R.drawable.sample_powdery_mildew_1, R.drawable.sample_powdery_mildew_2, R.drawable.sample_powdery_mildew_3, R.drawable.sample_powdery_mildew_4, R.drawable.sample_powdery_mildew_5),
            symptoms = "• Mặt lá, hoa hoặc chùm quả non có thể phủ lớp phấn trắng như bột.\n• Phần mô non bị hại suy yếu, hoa dễ khô và giảm khả năng đậu quả.\n• Dấu hiệu thường rõ trong giai đoạn cây ra hoa, đậu quả.\n• Khi phấn lan rộng, kiểm tra cả chồi non và chùm hoa để đánh giá mức độ.",
            prevention = "• Thu gom bộ phận rụng, cắt bỏ cành già và phần nhiễm bệnh sau thu hoạch.\n• Tạo tán thoáng, giảm nơi giữ ẩm và giúp kiểm tra phát hoa dễ hơn.\n• Bón phân cân đối, không thúc đạm quá mức.\n• Theo dõi từ lúc phát hoa; nếu cần xử lý thuốc, dùng theo nhãn và tránh ảnh hưởng thụ phấn.",
            references = listOf(
                ReferenceLink("Sở NN&MT Lai Châu", "https://sonnmt.laichau.gov.vn/tin-tuc-thong-ke/tang-cuong-phong-tru-sau-benh-hai-tren-cay-xoai.html"),
                ReferenceLink("Viện Cây ăn quả miền Nam", "https://sofri.org.vn/vi/tin-tuc/quy-trinh-khoa-hoc-cong-nghe/quy-trinh-ky-thuat-tham-canh-tong-hop-cay-xoai-cho-cac-tinh-nam-bo-745.html?download=2&id=0")
            )
        )
        "Red_Rust" -> FactCheckedDiseaseContent(
            englishName = "Red Rust / Algal Leaf Spot",
            guideImageRes = R.drawable.guide_red_rust,
            galleryImages = intArrayOf(R.drawable.sample_red_rust_1, R.drawable.sample_red_rust_2, R.drawable.sample_red_rust_3, R.drawable.sample_red_rust_4, R.drawable.sample_red_rust_5),
            symptoms = "• Trên lá có đốm tròn cam, nâu đỏ hoặc màu rỉ sắt.\n• Đốm thường hơi nhô lên, bề mặt có cảm giác như lớp nhung và dễ thấy ở mặt trên lá.\n• Các đốm có thể liên kết thành mảng khi bệnh nặng.\n• Mảng bệnh rộng làm giảm diện tích quang hợp của lá.",
            prevention = "• Trồng với mật độ hợp lý, cắt tỉa để ánh sáng và gió đi qua tán.\n• Thoát nước tốt trong mùa mưa, không để vườn ẩm kéo dài.\n• Tỉa và tiêu hủy lá, cành bị nặng để giảm nguồn bệnh.\n• Duy trì chăm sóc và dinh dưỡng cân đối để cây phục hồi tốt.",
            references = listOf(
                ReferenceLink("Khuyến nông Việt Nam", "https://khuyennongvn.gov.vn/khoa-hoc-cong-nghe/khcn-trong-nuoc/phong-tri-benh-dom-rong-tren-cay-an-trai-trong-mua-mua-17309.html"),
                ReferenceLink("Chi cục TT&BVTV TP.HCM", "https://chicucttbvtvhcm.gov.vn/cay-an-qua/benh-dom-rong-471.html")
            )
        )
        else -> FactCheckedDiseaseContent(
            englishName = "Sooty Mold",
            guideImageRes = R.drawable.guide_sooty_mold,
            galleryImages = intArrayOf(R.drawable.sample_sooty_mold_1, R.drawable.sample_sooty_mold_2, R.drawable.sample_sooty_mold_3, R.drawable.sample_sooty_mold_4, R.drawable.sample_sooty_mold_5),
            symptoms = "• Bề mặt lá có lớp muội đen hoặc mảng đen như bồ hóng.\n• Lớp nấm thường phát triển trên mật ngọt do rầy, rệp hay côn trùng chích hút tiết ra.\n• Lá bị phủ dày nhận ánh sáng kém và giảm quang hợp.\n• Nên kiểm tra mặt dưới lá, chồi và cuống lá để tìm rầy, rệp đi kèm.",
            prevention = "• Ưu tiên quản lý rầy, rệp và các côn trùng chích hút tạo mật ngọt.\n• Cắt tỉa cành để tán thông thoáng và thuận tiện kiểm tra ổ dịch.\n• Theo dõi lá non, chồi non và cuống lá, nơi côn trùng thường tập trung.\n• Chăm sóc cây khỏe, chỉ chọn biện pháp bảo vệ thực vật theo danh mục và hướng dẫn trên nhãn.",
            references = listOf(
                ReferenceLink("Chi cục TT&BVTV TP.HCM", "https://chicucttbvtvhcm.gov.vn/cay-an-qua/benh-bo-hong-493.html"),
                ReferenceLink("Viện Cây ăn quả miền Nam", "https://sofri.org.vn/vi/tin-tuc/quy-trinh-khoa-hoc-cong-nghe/quy-trinh-ky-thuat-tham-canh-tong-hop-cay-xoai-cho-cac-tinh-nam-bo-745.html?download=2&id=0")
            )
        )
    }

    private fun displayName(modelLabel: String): String = when (modelLabel) {
        "Anthracnose" -> getString(R.string.anthracnose_name)
        "Dieback" -> getString(R.string.dieback_name)
        "Gall_Midge" -> getString(R.string.gall_midge_name)
        "Healthy" -> getString(R.string.healthy_name)
        "Powdery_Mildew" -> getString(R.string.powdery_mildew_name)
        "Red_Rust" -> getString(R.string.red_rust_name)
        else -> getString(R.string.sooty_mold_name)
    }

    private fun setStatus(message: String) {
        statusText.text = message
    }

    private fun showInferenceProgress(show: Boolean) {
        inferenceProgress.visibility = if (show) View.VISIBLE else View.GONE
        modelButton.isEnabled = !show
        camToggleButton.isEnabled = !show && latestCaptured != null
    }

    private enum class InferenceModel(val label: Int, val assetPrefix: String, val detailedCamAsset: String? = null) {
        MANGO_MAMBA(R.string.model_mango_mamba, "mango_mamba_v3_phase3_320_cam"),
        MOBILENET_V2(R.string.model_mobilenet_v2, "mobilenet_v2_vn_224_cam", "mobilenet_v2_vn_224_layercam.onnx")
    }

    private data class Prediction(
        val modelLabel: String,
        val confidence: Float,
        val latencyMs: Double
    )

    private data class CapturedPrediction(
        val model: InferenceModel,
        val prediction: Prediction,
        val photo: CapturedPhoto?
    )

    private data class CapturedPhoto(
        val bitmap: Bitmap,
        val heatmap: Bitmap,
        val cropBounds: RectF,
        val detailedInput: FloatArray?
    )

    private data class PreparedInput(val tensorData: FloatArray, val cropBounds: RectF)

    private data class ModelSpec(
        val inputName: String,
        val imageSize: Int,
        val resizeShortSide: Int,
        val classNames: List<String>,
        val classifierWeights: Array<FloatArray>,
        val featureHeight: Int,
        val featureWidth: Int,
        val means: FloatArray,
        val stds: FloatArray
    )

    private data class ModelRuntime(val spec: ModelSpec, val session: OrtSession)

    private data class BatchEntry(val expectedLabel: String, val file: File)

    private data class FactCheckedDiseaseContent(
        val englishName: String,
        val guideImageRes: Int,
        val galleryImages: IntArray,
        val symptoms: String,
        val prevention: String,
        val references: List<ReferenceLink>
    )

    private data class ReferenceLink(val title: String, val url: String) {
        val uri: Uri get() = Uri.parse(url)
    }
}

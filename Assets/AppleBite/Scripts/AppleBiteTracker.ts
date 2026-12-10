import { IK } from "InteractionKit.lspkg/IK"

const GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta/models/"
// Cost: thinking tokens are billed as output, so spend less when the crop makes the apple obvious.
const THINKING_BUDGET_CROP = 256
const THINKING_BUDGET_FULL = 512
const SCAN_INTERVAL_S = 2.5
// While the detector tracks the apple, Gemini only re-checks the bite.
const TRACKING_SCAN_S = 4
// Nothing in view: back off so an empty room doesn't keep paying for scans.
const IDLE_SCAN_MAX_S = 10
// Crop side as a fraction of the frame's shorter side; the apple fills about a third of it.
const CROP_FRACTION = 0.45
const MAX_BACKOFF_S = 30
const MISSES_BEFORE_HIDE = 3
const SCANS_TO_SWITCH = 2
const LABEL_OFFSET_CM = 9
const EDITOR_FALLBACK_DEPTH_CM = 60
const DEPTH_GUESS_CM = 50
const DEPTH_REFINE_STEPS = 3
const MAX_DEPTH_CM = 150
// Detector score grid (cls output): 16 x 32 cells over the whole camera frame.
const GRID_W = 16
const GRID_H = 32
const DETECTOR_STALE_S = 1.0
const DETECTOR_LOG_INTERVAL_S = 1.0
// Only cells this close (in normalized image units) to the last known apple position count.
const SEARCH_WINDOW_X = 0.12
const SEARCH_WINDOW_Y = 0.12
const EFFECT_FADE_S = 0.6
// Pull each cap back from the very tip so it sits on the finger pad.
const CAP_TIP_INSET = 0.2
const WOBBLE_AMOUNT = 0.04
const PROMPT =
  "Find the single apple in this image. Reply with JSON only: " +
  '{"found": boolean, "box_2d": [ymin, xmin, ymax, xmax] normalized 0-1000, "bitten": boolean}. ' +
  "bitten is true if any part of the apple has been eaten: a bite mark, a missing chunk, " +
  "or exposed pale flesh or core. A whole, intact apple is bitten: false."

type AppleResult = { found: boolean; box_2d?: number[]; bitten?: boolean }

type DepthSnapshot = {
  colorTexture: Texture
  depth: Float32Array
  depthCamera: DeviceCamera
  worldFromDevice: mat4
}

type ColorFrame = { texture: Texture; timestamp: number }

@component
export class AppleBiteTracker extends BaseScriptComponent {
  @input
  @hint("Google AI Studio API key. Stored in the scene and the built Lens: never publish this build.")
  apiKey: string = ""

  @input
  @hint("Gemini model id, e.g. gemini-3.5-flash-lite")
  model: string = "gemini-3.5-flash-lite"

  @input
  @allowUndefined
  @hint("Apple shown on the tracked face once a bite is confirmed")
  appleHead: SceneObject

  @input
  @allowUndefined
  @hint("Glowing cap copied onto all ten fingertips while the apple is bitten")
  fingertipCap: SceneObject

  @input
  @allowUndefined
  @hint("On-device food detector for per-frame tracking. Without it, position comes from Gemini only.")
  detector: MLAsset

  @input
  @hint("Minimum detector score (0-1) to count as the apple")
  minScore: number = 0.12

  private cameraModule = require("LensStudio:CameraModule") as CameraModule
  private depthModule = require("LensStudio:DepthModule") as DepthModule
  private internetModule = require("LensStudio:InternetModule") as InternetModule
  private isEditor = global.deviceInfoSystem.isEditor()

  private camTexture: Texture
  private colorCamera: DeviceCamera
  private colorHistory: ColorFrame[] = []
  private latestPair: DepthSnapshot = null
  private depthSession: DepthFrameSession = null

  private label: Text
  private labelTransform: Transform
  private cameraTransform: Transform
  private targetPos: vec3 = null

  private scanEvent: DelayedCallbackEvent
  private backoffS = 0
  private misses = 0
  private switchStreak = 0
  private bitten = false
  private effectLevel = 0
  private appleBaseScale: vec3
  private caps: { transform: Transform; tip: string; inner: string; hand: "left" | "right" }[] = []
  private capBaseScale: vec3
  private detectorSeenAt = -1
  private detectorUv: vec2 = null
  // Last known apple center in the color image; seeded by Gemini, then followed by the detector.
  private trackUv: vec2 = null
  private lastDistance = 0
  private detectorLogAt = 0
  private detectorRuns = 0

  onAwake(): void {
    this.createEvent("OnStartEvent").bind(() => this.start())
    this.createEvent("UpdateEvent").bind(() => {
      this.followTarget()
      this.animateEffects()
    })
    this.createEvent("OnDestroyEvent").bind(() => this.depthSession?.stop())
  }

  private start(): void {
    if (this.appleHead) {
      this.appleBaseScale = this.appleHead.getTransform().getLocalScale()
      this.appleHead.enabled = false
    }
    this.createFingertipCaps()
    if (!this.apiKey) {
      print("[Apple] Set the Gemini API key on the AppleBiteTracker component in the Inspector.")
      return
    }
    this.cameraTransform = this.findCameraTransform()
    this.createLabel()
    this.startColorFeed()
    if (!this.isEditor) this.startDepthFeed()
    this.startDetector()

    this.scanEvent = this.createEvent("DelayedCallbackEvent")
    this.scanEvent.bind(() => this.scan())
    this.scanEvent.reset(1.0)
  }

  // Default_Color is the right camera on Specs (2026); full resolution so bites stay visible.
  private startColorFeed(): void {
    const camId = CameraModule.CameraId.Default_Color
    const request = CameraModule.createCameraRequest()
    request.cameraId = camId
    this.camTexture = this.cameraModule.requestCamera(request)
    this.colorCamera = global.deviceInfoSystem.getTrackingCameraForId(camId)
    ;(this.camTexture.control as CameraTextureProvider).onNewFrame.add((frame: CameraFrame) => {
      this.colorHistory.push({ texture: this.camTexture.copyFrame(), timestamp: frame.timestampSeconds })
      if (this.colorHistory.length > 5) this.colorHistory.shift()
    })
  }

  private startDepthFeed(): void {
    this.depthSession = this.depthModule.createDepthFrameSession()
    this.depthSession.onNewFrame.add((data: DepthFrameData) => {
      const color = this.closestColorFrame(data.timestampSeconds)
      if (!color) return
      const m = data.toWorldTrackingOriginFromDeviceRef
      // Deep copy: the runtime reuses the depth buffer and pose matrix.
      this.latestPair = {
        colorTexture: color.texture,
        depth: data.depthFrame.slice(),
        depthCamera: data.deviceCamera,
        worldFromDevice: mat4.fromColumns(m.column0, m.column1, m.column2, m.column3),
      }
    })
    this.depthSession.start()
  }

  private closestColorFrame(ts: number): ColorFrame | null {
    if (this.colorHistory.length === 0) return null
    return this.colorHistory.reduce((best, cur) =>
      Math.abs(cur.timestamp - ts) < Math.abs(best.timestamp - ts) ? cur : best
    )
  }

  private scan(): void {
    const snapshot = this.latestPair
    const texture = snapshot ? snapshot.colorTexture : this.colorHistory[this.colorHistory.length - 1]?.texture
    if (!texture) {
      print("[Apple] waiting for camera frames")
      this.scanEvent.reset(SCAN_INTERVAL_S)
      return
    }
    const camWorld = this.cameraTransform.getWorldTransform()
    const sentAt = getTime()
    const crop = this.trackUv ? this.cropAround(texture, this.trackUv) : null
    this.encode(crop ? crop.texture : texture)
      .then((b64) => this.askGemini(b64, crop ? THINKING_BUDGET_CROP : THINKING_BUDGET_FULL))
      .then((result) => {
        if (crop && result.box_2d && result.box_2d.length === 4) result.box_2d = this.cropBoxToFrame(result.box_2d, crop)
        print(`[Apple] ${(getTime() - sentAt).toFixed(1)}s ${crop ? "crop" : "full"} ${JSON.stringify(result)}`)
        this.backoffS = 0
        this.apply(result, snapshot, camWorld)
      })
      .catch((e) => {
        const msg = String(e)
        if (msg.indexOf("429") >= 0) this.backoffS = Math.min(Math.max(this.backoffS * 2, SCAN_INTERVAL_S), MAX_BACKOFF_S)
        print(`[Apple] scan failed: ${msg}`)
      })
      .finally(() => this.scanEvent.reset(Math.max(this.nextScanDelay(), this.backoffS)))
  }

  private nextScanDelay(): number {
    return this.trackUv ? TRACKING_SCAN_S : Math.min(SCAN_INTERVAL_S * (1 + this.misses), IDLE_SCAN_MAX_S)
  }

  // Square crop around the tracked apple: fewer image tokens, and the bite fills the frame.
  private cropAround(texture: Texture, center: vec2): { texture: Texture; origin: vec2; size: vec2 } {
    const src = ProceduralTextureProvider.createFromTexture(texture)
    const w = src.getWidth()
    const h = src.getHeight()
    const side = Math.round(Math.min(w, h) * CROP_FRACTION)
    const x0 = Math.min(Math.max(Math.round(center.x * w - side / 2), 0), w - side)
    const yTop = Math.min(Math.max(Math.round(center.y * h - side / 2), 0), h - side)
    const pixels = new Uint8Array(side * side * 4)
    // getPixels counts rows from the bottom; uv counts from the top.
    ;(src.control as ProceduralTextureProvider).getPixels(x0, h - yTop - side, side, side, pixels)
    const out = ProceduralTextureProvider.create(side, side, Colorspace.RGBA)
    ;(out.control as ProceduralTextureProvider).setPixels(0, 0, side, side, pixels)
    return { texture: out, origin: new vec2(x0 / w, yTop / h), size: new vec2(side / w, side / h) }
  }

  private cropBoxToFrame(box: number[], crop: { origin: vec2; size: vec2 }): number[] {
    const [ymin, xmin, ymax, xmax] = box
    return [
      (crop.origin.y + (ymin / 1000) * crop.size.y) * 1000,
      (crop.origin.x + (xmin / 1000) * crop.size.x) * 1000,
      (crop.origin.y + (ymax / 1000) * crop.size.y) * 1000,
      (crop.origin.x + (xmax / 1000) * crop.size.x) * 1000,
    ]
  }

  // One encode at a time: concurrent encodeTextureAsync calls crash the Lens on Specs.
  private encode(texture: Texture): Promise<string> {
    return new Promise((resolve, reject) =>
      Base64.encodeTextureAsync(texture, resolve, () => reject("encode failed"), CompressionQuality.HighQuality, EncodingType.Jpg)
    )
  }

  private async askGemini(imageB64: string, thinkingBudget: number): Promise<AppleResult> {
    const body = {
      contents: [{ role: "user", parts: [{ text: PROMPT }, { inlineData: { mimeType: "image/jpeg", data: imageB64 } }] }],
      generationConfig: { responseMimeType: "application/json", thinkingConfig: { thinkingBudget } },
    }
    const response = await this.internetModule.fetch(`${GEMINI_BASE}${this.model}:generateContent`, {
      method: "POST",
      headers: { "Content-Type": "application/json", "x-goog-api-key": this.apiKey },
      body: JSON.stringify(body),
    })
    const raw = await response.text()
    if (response.status !== 200) throw `HTTP ${response.status}: ${raw.substring(0, 200)}`
    const parts = JSON.parse(raw).candidates?.[0]?.content?.parts ?? []
    // With thinking on, skip any thought parts and take the answer text.
    const text = parts.filter((p) => !p.thought && p.text).map((p) => p.text).join("")
    if (!text) throw "empty response"
    try {
      return JSON.parse(text) as AppleResult
    } catch (e) {
      throw "bad JSON: " + text
    }
  }

  private apply(result: AppleResult, snapshot: DepthSnapshot, camWorld: mat4): void {
    if (!result.found || !result.box_2d || result.box_2d.length !== 4) {
      if (++this.misses >= MISSES_BEFORE_HIDE && !this.detectorFresh()) {
        this.label.getSceneObject().enabled = false
        this.trackUv = null
      }
      return
    }
    this.misses = 0

    // Switch fresh <-> bitten only after consecutive scans agree, so one bad answer can't flicker the effects.
    this.switchStreak = !!result.bitten !== this.bitten ? this.switchStreak + 1 : 0
    if (this.switchStreak >= SCANS_TO_SWITCH) {
      this.bitten = !!result.bitten
      this.switchStreak = 0
      print(`[Apple] state -> ${this.bitten ? "bitten: effects on" : "fresh: effects off"}`)
    }
    this.label.text = this.bitten ? "Apple Bite!" : "Apple Fresh"

    const [ymin, xmin, ymax, xmax] = result.box_2d
    if (this.detectorUv) {
      const u = this.detectorUv
      const inside = u.x * 1000 >= xmin && u.x * 1000 <= xmax && u.y * 1000 >= ymin && u.y * 1000 <= ymax
      print(`[Apple] detector ${inside ? "agrees" : "DISAGREES"} with Gemini box`)
    }
    // The detector owns position while it sees the apple; Gemini is the fallback.
    if (this.detectorFresh()) return

    const uv = new vec2((xmin + xmax) / 2000, (ymin + ymax) / 2000)
    this.trackUv = uv
    const world = snapshot ? this.depthToWorld(uv, snapshot) : this.editorFallback(uv, camWorld)
    if (!world) {
      print("[Apple] no valid depth at apple center; keeping last position")
      return
    }
    print(`[Apple] placed by Gemini at ${world}`)
    this.placeAt(world)
  }

  private placeAt(world: vec3): void {
    this.targetPos = world.add(vec3.up().uniformScale(LABEL_OFFSET_CM))
    const obj = this.label.getSceneObject()
    if (!obj.enabled) {
      this.labelTransform.setWorldPosition(this.targetPos)
      obj.enabled = true
    }
  }

  private detectorFresh(): boolean {
    return this.detectorSeenAt >= 0 && getTime() - this.detectorSeenAt < DETECTOR_STALE_S
  }

  private startDetector(): void {
    if (!this.detector) {
      print("[Apple] no detector model set; tracking with Gemini only")
      return
    }
    const ml = this.getSceneObject().createComponent("Component.MLComponent") as MLComponent
    ml.model = this.detector
    ml.onLoadingFailed = (e: string) => print("[Apple] detector failed to load: " + e)
    ml.onLoadingFinished = () => {
      ml.getInput("data").texture = this.camTexture
      ml.onRunningFinished = () => this.onDetection(ml.getOutput("cls").data)
      ml.runScheduled(true, MachineLearning.FrameTiming.Update, MachineLearning.FrameTiming.OnRender)
      print("[Apple] detector running")
    }
    ml.build([])
  }

  // Only the per-cell score grid is used: the best cell is the apple's center.
  // ponytail: one food object assumed; the box regression output is ignored.
  private onDetection(cls: Float32Array): void {
    this.detectorRuns++
    // Search only near the last known apple: the score alone can't tell the apple from background.
    let best = -1
    if (this.trackUv) {
      for (let i = 0; i < cls.length; i++) {
        const u = ((i % GRID_W) + 0.5) / GRID_W
        const v = (Math.floor(i / GRID_W) + 0.5) / GRID_H
        if (Math.abs(u - this.trackUv.x) > SEARCH_WINDOW_X || Math.abs(v - this.trackUv.y) > SEARCH_WINDOW_Y) continue
        if (best < 0 || cls[i] > cls[best]) best = i
      }
    }
    const raw = best >= 0 ? cls[best] : 0
    const score = raw >= 0 && raw <= 1 ? raw : 1 / (1 + Math.exp(-raw))
    const uv = new vec2(((best % GRID_W) + 0.5) / GRID_W, (Math.floor(best / GRID_W) + 0.5) / GRID_H)

    const now = getTime()
    if (now - this.detectorLogAt >= DETECTOR_LOG_INTERVAL_S) {
      const where = best >= 0 ? `${score.toFixed(2)} at (${uv.x.toFixed(2)}, ${uv.y.toFixed(2)})` : "none (waiting for Gemini to find the apple)"
      print(`[Apple] detector ${this.detectorRuns} runs/s, best in window ${where}`)
      this.detectorLogAt = now
      this.detectorRuns = 0
    }
    if (best < 0 || score < this.minScore) return
    this.trackUv = uv

    const world = this.latestPair
      ? this.depthToWorld(uv, this.latestPair)
      : this.isEditor
        ? this.editorFallback(uv, this.cameraTransform.getWorldTransform())
        : null
    if (!world) return
    this.detectorUv = uv
    this.detectorSeenAt = now
    this.misses = 0
    this.placeAt(world)
  }

  // The color camera and the depth camera are different cameras, so the right pixel in the
  // depth image depends on distance. Guess a distance, read depth there, re-aim along the
  // color ray with the measured point, and repeat until it settles.
  private depthToWorld(colorUv: vec2, s: DepthSnapshot): vec3 | null {
    // unproject is linear in distance: origin + distance * dir (avoids unprojecting at 0).
    const at1 = this.colorCamera.unproject(colorUv, 1)
    const dir = this.colorCamera.unproject(colorUv, 2).sub(at1)
    const origin = at1.sub(dir)
    // No depth here (the right side of the color image is outside the depth camera's view):
    // stay on the color ray at the last measured distance instead of freezing.
    const alongRay = () =>
      this.lastDistance > 0 ? s.worldFromDevice.multiplyPoint(origin.add(dir.uniformScale(this.lastDistance))) : null
    let distance = this.lastDistance > 0 ? this.lastDistance : DEPTH_GUESS_CM
    let point: vec3 = null
    for (let i = 0; i < DEPTH_REFINE_STEPS; i++) {
      const depthUv = s.depthCamera.project(origin.add(dir.uniformScale(distance)))
      if (depthUv.x < 0 || depthUv.x > 1 || depthUv.y < 0 || depthUv.y > 1) return alongRay()
      const res = s.depthCamera.resolution
      const d = this.medianDepth(s.depth, res.x, res.y, Math.floor(depthUv.x * res.x), Math.floor(depthUv.y * res.y))
      if (d == null || d > MAX_DEPTH_CM) return alongRay()
      point = s.depthCamera.unproject(depthUv, d)
      distance = point.sub(origin).dot(dir) / dir.dot(dir)
    }
    this.lastDistance = distance
    return s.worldFromDevice.multiplyPoint(point)
  }

  private medianDepth(depth: Float32Array, w: number, h: number, x: number, y: number): number | null {
    const samples: number[] = []
    for (let dy = -1; dy <= 1; dy++) {
      for (let dx = -1; dx <= 1; dx++) {
        const nx = x + dx, ny = y + dy
        if (nx < 0 || nx >= w || ny < 0 || ny >= h) continue
        const v = depth[nx + ny * w]
        if (v > 0) samples.push(v)
      }
    }
    if (samples.length === 0) return null
    samples.sort((a, b) => a - b)
    return samples[Math.floor(samples.length / 2)]
  }

  // ponytail: editor has no depth, so place along the camera ray at a fixed distance.
  private editorFallback(uv: vec2, camWorld: mat4): vec3 {
    const x = (uv.x - 0.5) * EDITOR_FALLBACK_DEPTH_CM
    const y = (0.5 - uv.y) * EDITOR_FALLBACK_DEPTH_CM
    return camWorld.multiplyPoint(new vec3(x, y, -EDITOR_FALLBACK_DEPTH_CM))
  }

  private createFingertipCaps(): void {
    if (!this.fingertipCap) return
    const template = this.fingertipCap.getComponent("Component.RenderMeshVisual")
    this.capBaseScale = this.fingertipCap.getTransform().getWorldScale()
    this.fingertipCap.enabled = false
    const fingers = [
      ["thumbTip", "thumbMidJoint"],
      ["indexTip", "indexUpperJoint"],
      ["middleTip", "middleUpperJoint"],
      ["ringTip", "ringUpperJoint"],
      ["pinkyTip", "pinkyUpperJoint"],
    ]
    for (const hand of ["left", "right"] as const) {
      for (const [tip, inner] of fingers) {
        const obj = global.scene.createSceneObject(`Cap_${hand}_${tip}`)
        obj.layer = this.fingertipCap.layer
        const visual = obj.createComponent("Component.RenderMeshVisual")
        visual.mesh = template.mesh
        visual.mainMaterial = template.mainMaterial
        obj.enabled = false
        this.caps.push({ transform: obj.getTransform(), tip, inner, hand })
      }
    }
  }

  // All effects share one 0-1 level that eases toward the current state, so they grow in and shrink out together.
  private animateEffects(): void {
    const target = this.bitten ? 1 : 0
    const step = getDeltaTime() / EFFECT_FADE_S
    this.effectLevel = target > this.effectLevel ? Math.min(target, this.effectLevel + step) : Math.max(target, this.effectLevel - step)
    const on = this.effectLevel > 0
    const pop = this.easeOutBack(this.effectLevel)
    const t = getTime()

    if (this.appleHead) {
      this.appleHead.enabled = on
      if (on) {
        const wobble = WOBBLE_AMOUNT * Math.sin(3 * t)
        const b = this.appleBaseScale.uniformScale(pop)
        this.appleHead.getTransform().setLocalScale(new vec3(b.x * (1 - wobble / 2), b.y * (1 + wobble), b.z * (1 - wobble / 2)))
      }
    }

    const pulse = 1 + 0.08 * Math.sin(6 * t)
    for (const cap of this.caps) {
      const hand = IK.HandInputData.getHand(cap.hand)
      const visible = on && hand.isTracked()
      cap.transform.getSceneObject().enabled = visible
      if (!visible) continue
      const tip = (hand as any)[cap.tip].position as vec3
      const inner = (hand as any)[cap.inner].position as vec3
      cap.transform.setWorldPosition(vec3.lerp(tip, inner, CAP_TIP_INSET))
      cap.transform.setWorldScale(this.capBaseScale.uniformScale(pop * pulse))
    }
  }

  private easeOutBack(x: number): number {
    const c = 1.70158
    return 1 + (c + 1) * Math.pow(x - 1, 3) + c * Math.pow(x - 1, 2)
  }

  private followTarget(): void {
    if (!this.targetPos || !this.labelTransform) return
    const t = 1 - Math.exp(-10 * getDeltaTime())
    this.labelTransform.setWorldPosition(vec3.lerp(this.labelTransform.getWorldPosition(), this.targetPos, t))
    const toCam = this.cameraTransform.getWorldPosition().sub(this.labelTransform.getWorldPosition())
    toCam.y = 0
    if (toCam.length > 0.001) this.labelTransform.setWorldRotation(quat.lookAt(toCam.normalize(), vec3.up()))
  }

  private createLabel(): void {
    const obj = global.scene.createSceneObject("AppleLabel")
    obj.layer = this.cameraTransform.getSceneObject().getComponent("Component.Camera").renderLayer
    this.label = obj.createComponent("Component.Text") as Text
    this.label.text = "Apple Fresh"
    this.label.size = 48
    this.label.horizontalAlignment = HorizontalAlignment.Center
    this.label.verticalAlignment = VerticalAlignment.Center
    this.label.worldSpaceRect = Rect.create(-12, 12, -3, 3)
    this.labelTransform = obj.getTransform()
    obj.enabled = false
  }

  private findCameraTransform(): Transform {
    for (let i = 0; i < global.scene.getRootObjectsCount(); i++) {
      const cam = this.findCamera(global.scene.getRootObject(i))
      if (cam) return cam.getTransform()
    }
    throw new Error("[Apple] no Camera in scene")
  }

  private findCamera(obj: SceneObject): SceneObject | null {
    if (obj.getComponent("Component.Camera")) return obj
    for (let i = 0; i < obj.getChildrenCount(); i++) {
      const found = this.findCamera(obj.getChild(i))
      if (found) return found
    }
    return null
  }
}

/**
 * HouseDetectionController
 *
 * Minimal SnapML object detection for Specs.
 *  - Streams the Specs camera into an MLComponent running house_detection.onnx
 *  - Decodes the SSD-style output (same math as the Object Detection template's MLController)
 *  - Keeps only the single strongest detection (TopK = 1) and moves a flat square onto it.
 *
 * The square is parented to the main camera, so it sits at a fixed distance in front of the
 * wearer and is positioned using the camera field of view. This is an approximation
 * (the SnapML camera and the wearer's view are not identical), good enough for a test.
 */
@component
export class HouseDetectionController extends BaseScriptComponent {
  @input
  @hint("house_detection.onnx")
  model: MLAsset;

  @input
  @hint("Main camera object; the square is parented to it")
  cameraObject: SceneObject;

  @input
  @hint("Square object shown over the detection (a plane mesh, 1x1 unit)")
  square: SceneObject;

  @input
  @hint("Minimum score to accept a detection")
  confidenceThreshold: number = 0.5;

  @input
  @hint("Overlap threshold for non-max suppression")
  nmsThreshold: number = 0.45;

  @input
  @hint("Keep only this many detections (1 = strongest only)")
  topK: number = 1;

  @input
  @hint("Distance in cm in front of the camera where the square is drawn")
  squareDistanceCm: number = 100;

  @input
  @hint("Smoothing 0..0.95 (higher = steadier, slower)")
  smoothing: number = 0.5;

  @input
  @hint("Log model input/output names and best score once per second")
  debugLogs: boolean = true;

  private cameraModule: any = require("LensStudio:CameraModule");
  private ml: MLComponent;
  private cam: Camera;
  private locData: Float32Array;
  private clsData: Float32Array;
  private anchors: number[][] = [];
  private inputTransformer: Transformer;
  private ready = false;
  private lastLog = 0;
  // Smoothed square state in normalised screen space (-1..1)
  private cur = { x: 0, y: 0, w: 0, h: 0 };
  private visible = false;

  onAwake() {
    this.createEvent("OnStartEvent").bind(() => this.start());
    this.createEvent("UpdateEvent").bind(() => this.update());
  }

  private start() {
    if (!this.model || !this.square || !this.cameraObject) {
      print("HouseDetection: set model, cameraObject and square inputs");
      return;
    }
    this.cam = this.cameraObject.getComponent("Component.Camera");
    this.square.setParent(this.cameraObject);
    this.square.enabled = false;

    // 1) Camera texture
    const req = CameraModule.createCameraRequest();
    req.cameraId = global.deviceInfoSystem.isEditor()
      ? CameraModule.CameraId.Default_Color
      : CameraModule.CameraId.Right_Color;
    const camTex = this.cameraModule.requestCamera(req);

    // 2) ML component created in code with the model
    this.ml = this.sceneObject.createComponent("Component.MLComponent");
    this.ml.model = this.model;
    this.ml.inferenceMode = MachineLearning.InferenceMode.Auto;
    this.ml.onLoadingFinished = () => this.onLoaded(camTex);
    this.ml.onLoadingFailed = (e) => print("HouseDetection: model load failed: " + e);
    this.ml.build([]);
  }

  private onLoaded(camTex: Texture) {
    const inputs = this.ml.getInputs();
    const outputs = this.ml.getOutputs();
    // Look these up by logging: names and shapes depend on the model.
    inputs.forEach((i) => print("HouseDetection input: " + i.name + " shape " + i.shape));
    outputs.forEach((o) => print("HouseDetection output: " + o.name + " shape " + o.shape));

    const input = this.ml.getInput(inputs[0].name);
    input.texture = camTex;
    this.inputTransformer = input.transformer;

    // Class scores output has one value per anchor; box output has four.
    let loc = outputs[0];
    let cls = outputs[1];
    if (outputs[0].shape.z < outputs[1].shape.z) {
      loc = outputs[1];
      cls = outputs[0];
    }
    // Prefer the template's usual names when present.
    for (const o of outputs) {
      if (o.name === "loc") loc = o;
      if (o.name === "cls") cls = o;
    }
    this.locData = this.ml.getOutput(loc.name).data;
    this.clsData = this.ml.getOutput(cls.name).data;
    print("HouseDetection using loc=" + loc.name + " cls=" + cls.name);

    // Anchor centres on the loc grid (same as MLController.js)
    const w = loc.shape.x;
    const h = loc.shape.y;
    this.anchors = [];
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        this.anchors.push([(x + 0.5) / w, (y + 0.5) / h]);
      }
    }

    this.ml.runScheduled(true, MachineLearning.FrameTiming.Update, MachineLearning.FrameTiming.Update);
    this.ready = true;
  }

  private update() {
    if (!this.ready) return;
    const det = this.bestDetection();
    if (!det) {
      this.visible = false;
      this.square.enabled = false;
      return;
    }
    const t = 1 - Math.min(0.95, Math.max(0, this.smoothing));
    if (!this.visible) {
      this.cur = { x: det.x, y: det.y, w: det.w, h: det.h };
    } else {
      this.cur.x += (det.x - this.cur.x) * t;
      this.cur.y += (det.y - this.cur.y) * t;
      this.cur.w += (det.w - this.cur.w) * t;
      this.cur.h += (det.h - this.cur.h) * t;
    }
    this.visible = true;
    this.placeSquare();
  }

  /** Move the square to the smoothed box (normalised -1..1 screen space). */
  private placeSquare() {
    const d = this.squareDistanceCm;
    const halfH = d * Math.tan(this.cam.fov / 2);
    const halfW = halfH * this.cam.aspect;
    const tr = this.square.getTransform();
    tr.setLocalPosition(new vec3(this.cur.x * halfW, this.cur.y * halfH, -d));
    // Make the square a true square matching the larger box side.
    const side = Math.max(this.cur.w * halfW, this.cur.h * halfH);
    tr.setLocalScale(new vec3(side, side, 1));
    tr.setLocalRotation(quat.quatIdentity());
    this.square.enabled = true;
  }

  /** Decode scores + boxes, run NMS, return the strongest box (centre x/y, width/height in -1..1). */
  private bestDetection(): { x: number; y: number; w: number; h: number } | null {
    const boxes: number[][] = [];
    const scores: number[] = [];
    let best = 0;
    for (let j = 0; j < this.anchors.length; j++) {
      const s = this.clsData[j];
      if (s > best) best = s;
      if (s > this.confidenceThreshold) {
        const a = this.anchors[j];
        const bx = a[0] + this.locData[j * 4];
        const by = a[1] + this.locData[j * 4 + 1];
        const bw = this.locData[j * 4 + 2] * 0.5;
        const bh = this.locData[j * 4 + 3] * 0.5;
        boxes.push([bx - bw, by - bh, bx + bw, by + bh]);
        scores.push(s);
      }
    }
    if (this.debugLogs && getTime() - this.lastLog > 1) {
      this.lastLog = getTime();
      print("HouseDetection best score " + best.toFixed(2) + ", candidates " + boxes.length);
    }
    if (boxes.length === 0) return null;

    const keep = this.nms(boxes, scores, this.nmsThreshold, Math.max(1, Math.floor(this.topK)));
    const b = boxes[keep[0]];
    let x = Math.max(Math.min(1, 2 * b[0] - 1), -1);
    let y = Math.max(Math.min(1, 1 - 2 * b[3]), -1);
    let w = Math.max(Math.min(2, 2 * (b[2] - b[0])), 0) * 0.5;
    let h = Math.max(Math.min(2, 2 * (b[3] - b[1])), 0) * 0.5;
    const inv = this.inputTransformer.inverseMatrix;
    const tl = this.xform(x - w, y - h, inv);
    const br = this.xform(x + w, y + h, inv);
    x = (tl.x + br.x) * 0.5;
    y = (tl.y + br.y) * 0.5;
    w = br.x - tl.x;
    h = br.y - tl.y;
    return { x, y, w, h };
  }

  private xform(x: number, y: number, m: mat3): vec2 {
    const v = new vec3(x, y, 1);
    return new vec2(m.column0.dot(v), m.column1.dot(v));
  }

  /** Standard non-max suppression; returns indices of kept boxes, strongest first. */
  private nms(boxes: number[][], scores: number[], thr: number, topK: number): number[] {
    const order = scores.map((_, i) => i).sort((a, b) => scores[b] - scores[a]);
    const area = (b: number[]) => (b[2] - b[0]) * (b[3] - b[1]);
    const keep: number[] = [];
    while (order.length > 0 && keep.length < topK) {
      const i = order.shift();
      keep.push(i);
      for (let k = order.length - 1; k >= 0; k--) {
        const o = boxes[order[k]];
        const b = boxes[i];
        const iw = Math.max(0, Math.min(b[2], o[2]) - Math.max(b[0], o[0]));
        const ih = Math.max(0, Math.min(b[3], o[3]) - Math.max(b[1], o[1]));
        const inter = iw * ih;
        if (inter / (area(b) + area(o) - inter) >= thr) order.splice(k, 1);
      }
    }
    return keep;
  }
}

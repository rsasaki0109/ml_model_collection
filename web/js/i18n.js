// UI strings (English / Japanese). Model names and summaries come from
// model.yaml and stay in English.

const STRINGS = {
  en: {
    tagline: "Run the collection's models on your own device. Nothing is uploaded.",
    "task.object_detection": "Detection",
    "task.face_detection": "Faces",
    "task.pose_estimation": "Pose",
    "task.image_classification": "Classify",
    "task.depth_estimation": "Depth",
    "task.background_removal": "Background",
    "src.sample": "Sample",
    "src.camera": "Camera",
    "src.media": "Photo / video",
    "btn.start": "Start",
    "btn.pause": "Pause",
    "btn.resume": "Resume",
    "btn.flip": "Switch camera",
    "btn.snapshot": "Save image",
    "btn.fullscreen": "Full screen",
    "btn.settings": "Settings",
    "btn.close": "Close",
    "btn.openFile": "Open .onnx",
    "btn.clearCache": "Delete cached models",
    "empty.title": "Pick a model to start",
    "empty.body": "It runs on the sample video first — then try your camera or a photo.",
    "load.downloading": "Downloading",
    "load.cached": "Loading from cache",
    "load.verifying": "Checking SHA-256",
    "load.session": "Preparing the model",
    "load.ready": "Ready",
    "load.failed": "Could not load",
    "src.url": "downloads from {host}",
    "src.site": "served with this site",
    "src.file": "open from disk",
    "src.fileHint": "Run python tools/fetch_model.py {name}, then open {path}.",
    "badge.cached": "cached",
    "tune.threshold": "Score threshold",
    "tune.overlay": "Overlay",
    "res.faces": "{n} face(s)",
    "res.persons": "{n} person(s)",
    "res.none": "nothing above the threshold",
    "res.relDepth": "Relative depth — bright = near",
    "res.metricDepth": "Metric depth, median {m} m — tap the image to read a value",
    "res.depthAt": "{d} m here",
    "res.alpha": "Background replaced",
    "set.backend": "Backend",
    "set.wasm": "WebAssembly (CPU)",
    "set.webgpu": "WebGPU (GPU)",
    "set.noWebgpu": "not available in this browser",
    "set.lang": "Language",
    "set.storage": "Storage",
    "set.about": "About",
    "err.camera": "Camera unavailable: {msg}. The page must be served over https or localhost.",
    "err.infer": "Inference failed: {msg}",
    "err.image": "Cannot open that file",
    "err.float64": "This graph computes in float64, which ONNX Runtime Web cannot run. Make a web copy with: python tools/build_web_catalog.py --stage web/models",
    "perf.fps": "FPS",
    "license.weights": "weights",
    "model.page": "model page",
    "btn.compare": "Compare two models",
    "cmp.empty": "tap a model card",
    "cmp.hint": "Tap a model card to put it in slot {s}. Both run on the same frame — any task.",
  },
  ja: {
    tagline: "コレクションのモデルを、あなたの端末だけで実行します。データは送信されません。",
    "task.object_detection": "物体検出",
    "task.face_detection": "顔検出",
    "task.pose_estimation": "姿勢推定",
    "task.image_classification": "画像分類",
    "task.depth_estimation": "深度推定",
    "task.background_removal": "背景除去",
    "src.sample": "サンプル",
    "src.camera": "カメラ",
    "src.media": "写真・動画",
    "btn.start": "開始",
    "btn.pause": "一時停止",
    "btn.resume": "再開",
    "btn.flip": "カメラ切替",
    "btn.snapshot": "画像を保存",
    "btn.fullscreen": "全画面",
    "btn.settings": "設定",
    "btn.close": "閉じる",
    "btn.openFile": ".onnx を開く",
    "btn.clearCache": "キャッシュしたモデルを削除",
    "empty.title": "モデルを選んでスタート",
    "empty.body": "まずサンプル動画で動きます。次にカメラや写真で試してみてください。",
    "load.downloading": "ダウンロード中",
    "load.cached": "キャッシュから読み込み中",
    "load.verifying": "SHA-256 を確認中",
    "load.session": "モデルを準備中",
    "load.ready": "準備完了",
    "load.failed": "読み込めませんでした",
    "src.url": "{host} からダウンロード",
    "src.site": "このサイトから配信",
    "src.file": "ディスクから開く",
    "src.fileHint": "python tools/fetch_model.py {name} を実行して {path} を開いてください。",
    "badge.cached": "キャッシュ済",
    "tune.threshold": "スコアしきい値",
    "tune.overlay": "重ね具合",
    "res.faces": "顔 {n} 件",
    "res.persons": "人物 {n} 人",
    "res.none": "しきい値を超える検出なし",
    "res.relDepth": "相対深度（明るいほど近い）",
    "res.metricDepth": "メートル深度・中央値 {m} m（画像をタップで値を表示）",
    "res.depthAt": "ここは {d} m",
    "res.alpha": "背景を置き換えました",
    "set.backend": "実行バックエンド",
    "set.wasm": "WebAssembly（CPU）",
    "set.webgpu": "WebGPU（GPU）",
    "set.noWebgpu": "このブラウザでは使えません",
    "set.lang": "言語",
    "set.storage": "ストレージ",
    "set.about": "このページについて",
    "err.camera": "カメラを使えません: {msg}（https か localhost で開く必要があります）",
    "err.infer": "推論に失敗しました: {msg}",
    "err.image": "このファイルは開けません",
    "err.float64": "このモデルは float64 で計算するため ONNX Runtime Web では動きません。python tools/build_web_catalog.py --stage web/models で Web 用コピーを作ってください。",
    "perf.fps": "FPS",
    "license.weights": "重み",
    "model.page": "モデルページ",
    "btn.compare": "2つのモデルを比較",
    "cmp.empty": "モデルカードをタップ",
    "cmp.hint": "カードをタップするとスロット{s}に入ります。両方を同じフレームで実行します（タスクが違ってもOK）。",
  },
};

let lang = localStorage.getItem("mlmc-lang")
  || ((navigator.language || "en").toLowerCase().startsWith("ja") ? "ja" : "en");

export function getLang() {
  return lang;
}

export function setLang(l) {
  lang = STRINGS[l] ? l : "en";
  localStorage.setItem("mlmc-lang", lang);
  document.documentElement.lang = lang;
  applyStatic();
}

/** Translated string ``key`` with {placeholders} filled from ``vars``. */
export function t(key, vars = {}) {
  const s = STRINGS[lang][key] ?? STRINGS.en[key] ?? key;
  return s.replace(/\{(\w+)\}/g, (_, k) => (k in vars ? vars[k] : `{${k}}`));
}

/** Fill every element carrying data-i18n (text) or data-i18n-title (title / aria-label). */
export function applyStatic(root = document) {
  for (const el of root.querySelectorAll("[data-i18n]")) el.textContent = t(el.dataset.i18n);
  for (const el of root.querySelectorAll("[data-i18n-title]")) {
    el.title = t(el.dataset.i18nTitle);
    el.setAttribute("aria-label", el.title);
  }
}

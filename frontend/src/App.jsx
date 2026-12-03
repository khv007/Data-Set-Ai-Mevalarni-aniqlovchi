import { useEffect, useRef, useState } from "react";
import {
  AlertTriangle,
  BookOpen,
  CheckCircle2,
  Cpu,
  Flame,
  Globe2,
  HeartPulse,
  ImagePlus,
  Info,
  Loader2,
  Search,
  Sparkles,
  Sun,
  Upload,
  X,
} from "lucide-react";

export default function App() {
  const [activeTab, setActiveTab] = useState("predict");
  const [health, setHealth] = useState(null);

  // Prediction state
  const [selectedFile, setSelectedFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [isDragging, setIsDragging] = useState(false);
  const [isLoading, setIsLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [selectedVariantIdx, setSelectedVariantIdx] = useState(0);
  const [errorMsg, setErrorMsg] = useState(null);

  // Catalog state
  const [catalog, setCatalog] = useState({ categories: [], items: [], total: 0 });
  const [selectedCategory, setSelectedCategory] = useState("");
  const [searchQuery, setSearchQuery] = useState("");
  const [modalItem, setModalItem] = useState(null);

  const fileInputRef = useRef(null);

  // Poll health until backend AI model finishes loading
  useEffect(() => {
    let cancelled = false;
    async function checkHealth() {
      try {
        const res = await fetch("/api/health");
        if (!res.ok) return;
        const data = await res.json();
        if (!cancelled) setHealth(data);
      } catch {
        if (!cancelled) setHealth({ status: "offline" });
      }
    }
    checkHealth();
    const timer = setInterval(checkHealth, 3000);
    return () => {
      cancelled = true;
      clearInterval(timer);
    };
  }, []);

  // Load catalog when backend is ready or filter changes
  useEffect(() => {
    if (health?.status !== "ready") return;
    const params = new URLSearchParams();
    if (selectedCategory) params.set("category", selectedCategory);
    if (searchQuery.trim()) params.set("q", searchQuery.trim());

    fetch(`/api/catalog?${params.toString()}`)
      .then((r) => r.json())
      .then((data) => setCatalog(data))
      .catch(() => {});
  }, [health?.status, selectedCategory, searchQuery]);

  // Support Ctrl+V image paste anywhere on the predict tab
  useEffect(() => {
    function handlePaste(e) {
      if (activeTab !== "predict") return;
      const items = e.clipboardData?.items;
      if (!items) return;
      for (const item of items) {
        if (item.type.startsWith("image/")) {
          const file = item.getAsFile();
          if (file) handleFileSelection(file);
          break;
        }
      }
    }
    window.addEventListener("paste", handlePaste);
    return () => window.removeEventListener("paste", handlePaste);
  }, [activeTab]);

  // Cleanup object URL
  useEffect(() => {
    return () => {
      if (previewUrl) URL.revokeObjectURL(previewUrl);
    };
  }, [previewUrl]);

  async function handleFileSelection(file) {
    if (!file || !file.type.startsWith("image/")) {
      setErrorMsg("Iltimos, faqat rasm faylini (JPG, PNG, WEBP) tanlang.");
      return;
    }
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    const url = URL.createObjectURL(file);
    setSelectedFile(file);
    setPreviewUrl(url);
    setErrorMsg(null);
    setResult(null);
    setSelectedVariantIdx(0);
    await analyzeImage(file);
  }

  async function analyzeImage(fileToAnalyze) {
    const file = fileToAnalyze || selectedFile;
    if (!file) return;

    setIsLoading(true);
    setErrorMsg(null);
    try {
      const formData = new FormData();
      formData.append("file", file);

      const res = await fetch("/api/predict", {
        method: "POST",
        body: formData,
      });
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.detail || "Tahlil qilishda xatolik yuz berdi");
      }
      setResult(data);
      setSelectedVariantIdx(0);
    } catch (err) {
      setErrorMsg(err.message || "Server bilan bog‘lanib bo‘lmadi");
    } finally {
      setIsLoading(false);
    }
  }

  function resetPrediction() {
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setSelectedFile(null);
    setPreviewUrl(null);
    setResult(null);
    setErrorMsg(null);
    setSelectedVariantIdx(0);
    if (fileInputRef.current) fileInputRef.current.value = "";
  }

  const displayedFruit =
    result?.is_fruit && result.top_k?.length
      ? result.top_k[selectedVariantIdx] || result.top_prediction
      : null;

  return (
    <div className="min-h-screen bg-gradient-to-br from-emerald-50/70 via-stone-50 to-amber-50/60">
      {/* Header */}
      <header className="sticky top-0 z-30 border-b border-stone-200/80 bg-white/85 backdrop-blur-md">
        <div className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-4 px-4 py-3.5 sm:px-6">
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-gradient-to-br from-emerald-500 to-teal-600 text-xl text-white shadow-sm">
              🍏
            </div>
            <div>
              <h1 className="text-lg font-bold tracking-tight text-stone-900">
                MevaAI
              </h1>
              <p className="text-xs text-stone-500">
                Meva va ularning navlarini aniqlovchi intellektual tizim
              </p>
            </div>
          </div>

          {/* Navigation + Status */}
          <div className="flex flex-wrap items-center gap-3">
            <nav className="flex rounded-xl bg-stone-100 p-1">
              <button
                onClick={() => setActiveTab("predict")}
                className={`flex items-center gap-1.5 rounded-lg px-3.5 py-1.5 text-sm font-medium transition ${
                  activeTab === "predict"
                    ? "bg-white text-emerald-700 shadow-sm"
                    : "text-stone-600 hover:text-stone-900"
                }`}
              >
                <Sparkles className="h-4 w-4" />
                Aniqlash
              </button>
              <button
                onClick={() => setActiveTab("catalog")}
                className={`flex items-center gap-1.5 rounded-lg px-3.5 py-1.5 text-sm font-medium transition ${
                  activeTab === "catalog"
                    ? "bg-white text-emerald-700 shadow-sm"
                    : "text-stone-600 hover:text-stone-900"
                }`}
              >
                <BookOpen className="h-4 w-4" />
                Katalog
                {health?.total_varieties ? (
                  <span className="rounded-full bg-emerald-100 px-1.5 py-0.5 text-[11px] font-semibold text-emerald-700">
                    {health.total_varieties}
                  </span>
                ) : null}
              </button>
            </nav>

            <StatusBadge health={health} />
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-6xl px-4 py-8 sm:px-6">
        {activeTab === "predict" ? (
          <div className="grid gap-8 lg:grid-cols-12">
            {/* Left Column: Upload & Preview */}
            <section className="lg:col-span-5">
              <div className="rounded-2xl border border-stone-200 bg-white p-5 shadow-sm">
                <div className="mb-4 flex items-center justify-between">
                  <h2 className="text-base font-semibold text-stone-900">
                    Meva rasmini yuklang
                  </h2>
                  {previewUrl && (
                    <button
                      onClick={resetPrediction}
                      className="inline-flex items-center gap-1 rounded-lg px-2.5 py-1 text-xs font-medium text-stone-500 transition hover:bg-stone-100 hover:text-stone-800"
                    >
                      <X className="h-3.5 w-3.5" />
                      Tozalash
                    </button>
                  )}
                </div>

                <input
                  ref={fileInputRef}
                  type="file"
                  accept="image/*"
                  className="hidden"
                  onChange={(e) => {
                    const file = e.target.files?.[0];
                    if (file) handleFileSelection(file);
                  }}
                />

                {!previewUrl ? (
                  <div
                    onDragOver={(e) => {
                      e.preventDefault();
                      setIsDragging(true);
                    }}
                    onDragLeave={() => setIsDragging(false)}
                    onDrop={(e) => {
                      e.preventDefault();
                      setIsDragging(false);
                      const file = e.dataTransfer.files?.[0];
                      if (file) handleFileSelection(file);
                    }}
                    onClick={() => fileInputRef.current?.click()}
                    className={`flex cursor-pointer flex-col items-center justify-center rounded-xl border-2 border-dashed px-6 py-14 text-center transition ${
                      isDragging
                        ? "border-emerald-500 bg-emerald-50/70"
                        : "border-stone-300 bg-stone-50/60 hover:border-emerald-400 hover:bg-emerald-50/30"
                    }`}
                  >
                    <div className="mb-3 flex h-14 w-14 items-center justify-center rounded-2xl bg-emerald-100 text-emerald-700">
                      <Upload className="h-7 w-7" />
                    </div>
                    <p className="text-sm font-semibold text-stone-800">
                      Rasmni shu yerga tashlang yoki tanlang
                    </p>
                    <p className="mt-1.5 text-xs text-stone-500">
                      JPG, PNG, WEBP (15 MB gacha) •{" "}
                      <span className="font-medium text-emerald-700">
                        Ctrl + V
                      </span>{" "}
                      orqali ham joylashtirish mumkin
                    </p>
                  </div>
                ) : (
                  <div className="space-y-4">
                    <div className="relative overflow-hidden rounded-xl border border-stone-200 bg-stone-100">
                      <img
                        src={previewUrl}
                        alt="Yuklangan meva"
                        className="max-h-80 w-full object-contain"
                      />
                      {isLoading && (
                        <div className="absolute inset-0 flex flex-col items-center justify-center bg-white/75 backdrop-blur-xs">
                          <Loader2 className="h-8 w-8 animate-spin text-emerald-600" />
                          <p className="mt-2 text-sm font-medium text-stone-700">
                            AI rasmni tahlil qilmoqda...
                          </p>
                        </div>
                      )}
                    </div>

                    <div className="flex gap-2.5">
                      <button
                        onClick={() => fileInputRef.current?.click()}
                        disabled={isLoading}
                        className="flex flex-1 items-center justify-center gap-2 rounded-xl border border-stone-300 bg-white px-4 py-2.5 text-sm font-medium text-stone-700 transition hover:bg-stone-50 disabled:opacity-50"
                      >
                        <ImagePlus className="h-4 w-4" />
                        Boshqa rasm
                      </button>
                      <button
                        onClick={() => analyzeImage()}
                        disabled={isLoading || health?.status !== "ready"}
                        className="flex flex-1 items-center justify-center gap-2 rounded-xl bg-emerald-600 px-4 py-2.5 text-sm font-semibold text-white shadow-sm transition hover:bg-emerald-700 disabled:opacity-50"
                      >
                        <Sparkles className="h-4 w-4" />
                        Qayta tahlil
                      </button>
                    </div>
                  </div>
                )}

                {errorMsg && (
                  <div className="mt-4 flex items-start gap-2.5 rounded-xl border border-red-200 bg-red-50 p-3.5 text-sm text-red-700">
                    <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
                    <span>{errorMsg}</span>
                  </div>
                )}

                {/* Quick Tips */}
                <div className="mt-5 rounded-xl bg-stone-50 p-4 text-xs leading-relaxed text-stone-600">
                  <p className="mb-1.5 font-semibold text-stone-800">
                    Tizim qanday ishlaydi?
                  </p>
                  <ul className="list-inside list-disc space-y-1">
                    <li>
                      <b>1-bosqich:</b> Rasmda meva borligini va asosiy turini
                      (masalan: <i>Olma</i>) aniqlaydi.
                    </li>
                    <li>
                      <b>2-bosqich:</b> O‘sha mevaning aniq navini (masalan:{" "}
                      <i>Granny Smith, Gala, Fuji, Semerenko</i>) ajratadi.
                    </li>
                    <li>
                      <b>Top-3 taqqoslash:</b> O‘xshash navlar bo‘yicha
                      ehtimollik foizlarini ko‘rsatadi.
                    </li>
                  </ul>
                </div>
              </div>
            </section>

            {/* Right Column: Result & Detailed Fruit Info */}
            <section className="lg:col-span-7">
              {!result && !isLoading && (
                <div className="flex h-full min-h-[420px] flex-col items-center justify-center rounded-2xl border border-dashed border-stone-300 bg-white/70 p-8 text-center">
                  <div className="mb-4 text-5xl">🍎 🍐 🍇 🍊</div>
                  <h3 className="text-lg font-semibold text-stone-800">
                    Tahlil natijasi shu yerda chiqadi
                  </h3>
                  <p className="mt-2 max-w-md text-sm text-stone-500">
                    Chap tomondan istalgan meva rasmini yuklang. Tizim mevaning
                    asosiy nomini, aniq navini, kaloriyasi, vitaminlari va
                    foydali xususiyatlarini chiqarib beradi.
                  </p>
                </div>
              )}

              {isLoading && !result && (
                <div className="flex h-full min-h-[420px] flex-col items-center justify-center rounded-2xl border border-stone-200 bg-white p-8">
                  <Loader2 className="h-10 w-10 animate-spin text-emerald-600" />
                  <p className="mt-3 text-sm font-medium text-stone-600">
                    Neyron tarmoq belgilarni tahlil qilmoqda...
                  </p>
                </div>
              )}

              {result && !result.is_fruit && (
                <div className="rounded-2xl border border-amber-200 bg-amber-50/70 p-6 shadow-sm">
                  <div className="flex items-start gap-4">
                    <div className="flex h-12 w-12 shrink-0 items-center justify-center rounded-2xl bg-amber-100 text-amber-700">
                      <AlertTriangle className="h-6 w-6" />
                    </div>
                    <div>
                      <h3 className="text-lg font-bold text-amber-900">
                        Meva aniq tanilmadi
                      </h3>
                      <p className="mt-1.5 text-sm leading-relaxed text-amber-800">
                        {result.message}
                      </p>
                      <div className="mt-4 flex flex-wrap gap-3 text-xs text-amber-700">
                        <span className="rounded-lg bg-white/80 px-2.5 py-1 font-medium">
                          Meva ehtimoli: {result.fruit_probability}%
                        </span>
                        <span className="rounded-lg bg-white/80 px-2.5 py-1 font-medium">
                          Vaqt: {result.inference_ms} ms
                        </span>
                      </div>
                    </div>
                  </div>
                </div>
              )}

              {result?.is_fruit && displayedFruit && (
                <div className="space-y-5">
                  {/* Main Result Card */}
                  <div className="rounded-2xl border border-stone-200 bg-white p-6 shadow-sm">
                    <div className="flex flex-wrap items-start justify-between gap-4">
                      <div className="flex items-center gap-4">
                        <div
                          className="flex h-16 w-16 items-center justify-center rounded-2xl text-4xl shadow-xs"
                          style={{
                            backgroundColor: `${displayedFruit.accent_color}18`,
                          }}
                        >
                          {displayedFruit.emoji}
                        </div>
                        <div>
                          <div className="flex flex-wrap items-center gap-2">
                            <span className="rounded-full bg-emerald-100 px-3 py-0.5 text-xs font-semibold text-emerald-800">
                              Asosiy meva: {result.category.name_uz} (
                              {result.category.confidence}%)
                            </span>
                            <span className="rounded-full bg-stone-100 px-2.5 py-0.5 text-xs font-medium text-stone-600">
                              {result.inference_ms} ms
                            </span>
                          </div>
                          <h2 className="mt-1.5 text-2xl font-extrabold tracking-tight text-stone-900">
                            {displayedFruit.variety_uz}
                          </h2>
                          <p className="text-xs italic text-stone-500">
                            {displayedFruit.latin_name}
                          </p>
                        </div>
                      </div>

                      <div className="text-right">
                        <div className="inline-flex items-center gap-1.5 rounded-xl bg-emerald-50 px-3.5 py-2 text-emerald-700">
                          <CheckCircle2 className="h-5 w-5" />
                          <span className="text-xl font-bold">
                            {displayedFruit.confidence}%
                          </span>
                        </div>
                        <p className="mt-1 text-[11px] text-stone-400">
                          Moslik darajasi
                        </p>
                      </div>
                    </div>

                    {/* Description */}
                    <p className="mt-5 text-sm leading-relaxed text-stone-700">
                      {displayedFruit.description_uz}
                    </p>

                    {/* Key Attributes Grid */}
                    <div className="mt-5 grid gap-3 sm:grid-cols-2">
                      <InfoTile
                        icon={<Flame className="h-4 w-4 text-orange-500" />}
                        label="Kaloriya (100g)"
                        value={`${displayedFruit.calories_per_100g} kkal`}
                      />
                      <InfoTile
                        icon={<Sun className="h-4 w-4 text-amber-500" />}
                        label="Pishish mavsumi"
                        value={displayedFruit.season}
                      />
                      <InfoTile
                        icon={<Globe2 className="h-4 w-4 text-sky-500" />}
                        label="Kelib chiqishi"
                        value={displayedFruit.origin}
                      />
                      <InfoTile
                        icon={<Sparkles className="h-4 w-4 text-emerald-500" />}
                        label="Ta’mi"
                        value={displayedFruit.taste}
                      />
                    </div>

                    {/* Vitamins */}
                    <div className="mt-5">
                      <p className="mb-2 text-xs font-semibold uppercase tracking-wider text-stone-400">
                        Asosiy vitamin va moddalar
                      </p>
                      <div className="flex flex-wrap gap-2">
                        {displayedFruit.vitamins.map((vit) => (
                          <span
                            key={vit}
                            className="rounded-lg border border-emerald-200 bg-emerald-50/70 px-3 py-1 text-xs font-medium text-emerald-800"
                          >
                            {vit}
                          </span>
                        ))}
                      </div>
                    </div>

                    {/* Benefits */}
                    <div className="mt-5 flex items-start gap-3 rounded-xl bg-emerald-50/60 p-4">
                      <HeartPulse className="mt-0.5 h-5 w-5 shrink-0 text-emerald-600" />
                      <div>
                        <p className="text-xs font-semibold text-emerald-900">
                          Salomatlik uchun foydasi
                        </p>
                        <p className="mt-0.5 text-sm text-emerald-800">
                          {displayedFruit.benefits_uz}
                        </p>
                      </div>
                    </div>
                  </div>

                  {/* Top-3 Alternative Varieties */}
                  {result.top_k?.length > 1 && (
                    <div className="rounded-2xl border border-stone-200 bg-white p-5 shadow-sm">
                      <div className="mb-3 flex items-center justify-between">
                        <h3 className="text-sm font-semibold text-stone-900">
                          Top-{result.top_k.length} ehtimoliy{" "}
                          {result.category.has_multiple_varieties
                            ? `${result.category.name_uz.toLowerCase()} navlari`
                            : "o‘xshash mevalar"}
                        </h3>
                        <span className="text-xs text-stone-400">
                          Batafsil ko‘rish uchun bosing
                        </span>
                      </div>
                      <div className="space-y-2.5">
                        {result.top_k.map((item, idx) => {
                          const isSelected = idx === selectedVariantIdx;
                          return (
                            <button
                              key={item.id}
                              onClick={() => setSelectedVariantIdx(idx)}
                              className={`w-full rounded-xl border p-3 text-left transition ${
                                isSelected
                                  ? "border-emerald-500 bg-emerald-50/50"
                                  : "border-stone-200 hover:border-stone-300 hover:bg-stone-50"
                              }`}
                            >
                              <div className="flex items-center justify-between text-sm">
                                <span className="flex items-center gap-2 font-medium text-stone-800">
                                  <span>{item.emoji}</span>
                                  <span>{item.variety_uz}</span>
                                </span>
                                <span className="font-semibold text-emerald-700">
                                  {item.confidence}%
                                </span>
                              </div>
                              <div className="mt-2 h-1.5 w-full overflow-hidden rounded-full bg-stone-200">
                                <div
                                  className="h-full rounded-full bg-emerald-500 transition-all"
                                  style={{
                                    width: `${Math.min(100, item.confidence)}%`,
                                  }}
                                />
                              </div>
                            </button>
                          );
                        })}
                      </div>
                    </div>
                  )}

                  {/* AI Disclaimer */}
                  <div className="flex items-start gap-2.5 rounded-xl border border-stone-200/80 bg-stone-100/70 px-4 py-3 text-xs leading-relaxed text-stone-500">
                    <Info className="mt-0.5 h-4 w-4 shrink-0 text-stone-400" />
                    <p>
                      <span className="font-semibold text-stone-600">
                        Eslatma:
                      </span>{" "}
                      Natijalar sun’iy intellekt tomonidan ehtimollik asosida
                      hisoblanadi. Tashqi ko‘rinishi o‘xshash navlarda tahlil
                      taxminiy bo‘lishi mumkin — aniqroq solishtirish uchun
                      yuqoridagi Top-3 navlarni ham ko‘rib chiqing.
                    </p>
                  </div>
                </div>
              )}
            </section>
          </div>
        ) : (
          /* Catalog Tab */
          <section className="space-y-6">
            <div className="flex flex-col gap-4 rounded-2xl border border-stone-200 bg-white p-5 shadow-sm sm:flex-row sm:items-center sm:justify-between">
              <div>
                <h2 className="text-lg font-bold text-stone-900">
                  Tizimga kiritilgan mevalar va navlar katalogi
                </h2>
                <p className="text-sm text-stone-500">
                  Jami {catalog.total} ta nav ko‘rsatilmoqda
                </p>
              </div>
              <div className="relative w-full sm:w-72">
                <Search className="pointer-events-none absolute top-1/2 left-3 h-4 w-4 -translate-y-1/2 text-stone-400" />
                <input
                  type="text"
                  value={searchQuery}
                  onChange={(e) => setSearchQuery(e.target.value)}
                  placeholder="Meva yoki nav qidirish..."
                  className="w-full rounded-xl border border-stone-300 py-2 pr-3 pl-9 text-sm outline-none focus:border-emerald-500"
                />
              </div>
            </div>

            {/* Category Pills */}
            <div className="flex flex-wrap gap-2">
              <button
                onClick={() => setSelectedCategory("")}
                className={`rounded-full px-3.5 py-1.5 text-xs font-semibold transition ${
                  selectedCategory === ""
                    ? "bg-emerald-600 text-white"
                    : "border border-stone-200 bg-white text-stone-600 hover:bg-stone-100"
                }`}
              >
                Barchasi
              </button>
              {catalog.categories.map((cat) => (
                <button
                  key={cat.id}
                  onClick={() => setSelectedCategory(cat.id)}
                  className={`rounded-full px-3.5 py-1.5 text-xs font-semibold transition ${
                    selectedCategory === cat.id
                      ? "bg-emerald-600 text-white"
                      : "border border-stone-200 bg-white text-stone-600 hover:bg-stone-100"
                  }`}
                >
                  {cat.name_uz} ({cat.count})
                </button>
              ))}
            </div>

            {/* Grid */}
            <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
              {catalog.items.map((item) => (
                <div
                  key={item.id}
                  onClick={() => setModalItem(item)}
                  className="cursor-pointer rounded-2xl border border-stone-200 bg-white p-5 shadow-xs transition hover:-translate-y-0.5 hover:border-emerald-300 hover:shadow-md"
                >
                  <div className="flex items-start justify-between gap-3">
                    <div className="flex items-center gap-3">
                      <div
                        className="flex h-12 w-12 items-center justify-center rounded-xl text-2xl"
                        style={{ backgroundColor: `${item.accent_color}18` }}
                      >
                        {item.emoji}
                      </div>
                      <div>
                        <span className="text-[11px] font-semibold uppercase tracking-wide text-emerald-700">
                          {item.category_uz}
                        </span>
                        <h3 className="text-sm font-bold text-stone-900">
                          {item.variety_uz}
                        </h3>
                      </div>
                    </div>
                    <span className="rounded-lg bg-stone-100 px-2 py-0.5 text-[11px] font-medium text-stone-600">
                      {item.calories_per_100g} kkal
                    </span>
                  </div>
                  <p className="mt-3 line-clamp-2 text-xs leading-relaxed text-stone-600">
                    {item.description_uz}
                  </p>
                  <div className="mt-3 flex flex-wrap gap-1.5">
                    {item.vitamins.slice(0, 3).map((v) => (
                      <span
                        key={v}
                        className="rounded-md bg-emerald-50 px-2 py-0.5 text-[11px] font-medium text-emerald-700"
                      >
                        {v}
                      </span>
                    ))}
                  </div>
                </div>
              ))}
            </div>
          </section>
        )}
      </main>

      {/* Catalog Detail Modal */}
      {modalItem && (
        <div
          onClick={() => setModalItem(null)}
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/40 p-4 backdrop-blur-xs"
        >
          <div
            onClick={(e) => e.stopPropagation()}
            className="w-full max-w-lg rounded-2xl bg-white p-6 shadow-xl"
          >
            <div className="flex items-start justify-between gap-4">
              <div className="flex items-center gap-3.5">
                <div
                  className="flex h-14 w-14 items-center justify-center rounded-2xl text-3xl"
                  style={{ backgroundColor: `${modalItem.accent_color}20` }}
                >
                  {modalItem.emoji}
                </div>
                <div>
                  <span className="text-xs font-semibold text-emerald-700">
                    {modalItem.category_uz}
                  </span>
                  <h3 className="text-xl font-bold text-stone-900">
                    {modalItem.variety_uz}
                  </h3>
                  <p className="text-xs italic text-stone-500">
                    {modalItem.latin_name}
                  </p>
                </div>
              </div>
              <button
                onClick={() => setModalItem(null)}
                className="rounded-lg p-1.5 text-stone-400 hover:bg-stone-100 hover:text-stone-700"
              >
                <X className="h-5 w-5" />
              </button>
            </div>

            <p className="mt-4 text-sm leading-relaxed text-stone-700">
              {modalItem.description_uz}
            </p>

            <div className="mt-4 grid grid-cols-2 gap-2.5 text-xs">
              <div className="rounded-xl bg-stone-50 p-3">
                <span className="text-stone-400">Kaloriya:</span>
                <p className="mt-0.5 font-semibold text-stone-800">
                  {modalItem.calories_per_100g} kkal / 100g
                </p>
              </div>
              <div className="rounded-xl bg-stone-50 p-3">
                <span className="text-stone-400">Mavsum:</span>
                <p className="mt-0.5 font-semibold text-stone-800">
                  {modalItem.season}
                </p>
              </div>
              <div className="rounded-xl bg-stone-50 p-3">
                <span className="text-stone-400">Ta’mi:</span>
                <p className="mt-0.5 font-semibold text-stone-800">
                  {modalItem.taste}
                </p>
              </div>
              <div className="rounded-xl bg-stone-50 p-3">
                <span className="text-stone-400">Kelib chiqishi:</span>
                <p className="mt-0.5 font-semibold text-stone-800">
                  {modalItem.origin}
                </p>
              </div>
            </div>

            <div className="mt-4 rounded-xl bg-emerald-50 p-3.5 text-xs text-emerald-900">
              <span className="font-semibold">Foydasi: </span>
              {modalItem.benefits_uz}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

function StatusBadge({ health }) {
  if (!health || health.status === "loading") {
    return (
      <span className="inline-flex items-center gap-1.5 rounded-full bg-amber-100 px-3 py-1 text-xs font-medium text-amber-800">
        <Loader2 className="h-3.5 w-3.5 animate-spin" />
        Model yuklanmoqda...
      </span>
    );
  }
  if (health.status !== "ready" || health.service !== "meva-ai") {
    return (
      <span className="inline-flex items-center gap-1.5 rounded-full bg-red-100 px-3 py-1 text-xs font-medium text-red-700">
        Backend ulanmagan
      </span>
    );
  }
  return (
    <span className="inline-flex items-center gap-1.5 rounded-full bg-emerald-100 px-3 py-1 text-xs font-medium text-emerald-800">
      <Cpu className="h-3.5 w-3.5" />
      AI Tayyor ({health.device?.toUpperCase()})
    </span>
  );
}

function InfoTile({ icon, label, value }) {
  return (
    <div className="flex items-start gap-2.5 rounded-xl border border-stone-100 bg-stone-50/70 p-3">
      <div className="mt-0.5 shrink-0">{icon}</div>
      <div>
        <p className="text-[11px] font-medium text-stone-400">{label}</p>
        <p className="text-xs font-semibold text-stone-800">{value}</p>
      </div>
    </div>
  );
}

/**
 * Service Worker — VOCAL MBTI Mobile PWA
 * - 셸 캐싱: 오프라인에서도 앱 로딩 가능
 * - 분석 API(/api/analyze*)는 network-only (실시간 분석 필요)
 * - 정적 자산은 stale-while-revalidate
 */

const CACHE_VERSION = "vmbti-v1.2.0-celeb-avatars";
const PRECACHE = [
  "/",
  "/manifest.json",
  "/static/css/app.css",
  "/static/js/app.js",
  "/static/js/recorder.js",
  "/static/js/frames.js",
  "/static/icons/icon.svg",
  "/static/icons/icon-192.png",
  "/static/icons/icon-512.png",
];

self.addEventListener("install", (event) => {
  event.waitUntil(
    caches.open(CACHE_VERSION).then(async (cache) => {
      // precache 실패해도 install은 통과시킨다 (개별 fetch는 catch)
      await Promise.all(
        PRECACHE.map((url) =>
          cache.add(new Request(url, { cache: "reload" })).catch(() => null)
        )
      );
      self.skipWaiting();
    })
  );
});

self.addEventListener("activate", (event) => {
  event.waitUntil(
    caches.keys().then((keys) =>
      Promise.all(
        keys.filter((k) => k !== CACHE_VERSION).map((k) => caches.delete(k))
      )
    ).then(() => self.clients.claim())
  );
});

self.addEventListener("fetch", (event) => {
  const req = event.request;
  const url = new URL(req.url);

  // 분석 API는 항상 네트워크 → 캐싱 금지
  if (url.pathname.startsWith("/api/analyze") || url.pathname.startsWith("/api/health")) {
    return; // 기본 fetch 동작
  }

  // /api/types — stale-while-revalidate (16타입 사전)
  if (url.pathname === "/api/types") {
    event.respondWith(
      caches.open(CACHE_VERSION).then(async (cache) => {
        const cached = await cache.match(req);
        const fetchPromise = fetch(req).then((res) => {
          if (res && res.ok) cache.put(req, res.clone());
          return res;
        }).catch(() => cached);
        return cached || fetchPromise;
      })
    );
    return;
  }

  // 셸/정적 자산 — cache-first
  if (req.method === "GET" && (url.origin === location.origin)) {
    event.respondWith(
      caches.match(req).then((cached) => {
        if (cached) return cached;
        return fetch(req).then((res) => {
          if (res && res.ok && res.type === "basic") {
            const clone = res.clone();
            caches.open(CACHE_VERSION).then((c) => c.put(req, clone));
          }
          return res;
        }).catch(() => caches.match("/"));
      })
    );
  }
});

// 메시지로 강제 업데이트
self.addEventListener("message", (event) => {
  if (event.data && event.data.type === "SKIP_WAITING") {
    self.skipWaiting();
  }
});

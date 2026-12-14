export default {
  async fetch(request, env) {
    const url = new URL(request.url);

    if (url.pathname.startsWith("/api/")) {
      const origin = (env.BACKEND_ORIGIN || "https://vedic-and-ayurveda.vercel.app").replace(/\/+$/, "");
      const targetUrl = `${origin}${url.pathname}${url.search}`;

      const headers = new Headers(request.headers);
      headers.delete("host");
      headers.set("x-forwarded-host", url.host);

      const init = {
        method: request.method,
        headers,
        redirect: "manual",
      };

      if (request.method !== "GET" && request.method !== "HEAD") {
        init.body = request.body;
      }

      return fetch(targetUrl, init);
    }

    return env.ASSETS.fetch(request);
  },
};

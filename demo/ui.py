"""Presentation layer for the demo: theme, CSS, animations and the landing page.

Pure UI. Nothing here touches the model, the scoring pipeline or the saved results —
it only decides how the app looks. `demo/app.py` imports THEME / CSS / HEAD and the
HTML blocks below and wires them around the unchanged functional components.
"""

import gradio as gr

# ---------------------------------------------------------------- design tokens
INK = "#0b1220"
BRAND = "#2563eb"
ACCENT = "#ea580c"

THEME = gr.themes.Soft(
    primary_hue=gr.themes.colors.blue,
    secondary_hue=gr.themes.colors.indigo,
    neutral_hue=gr.themes.colors.slate,
    radius_size=gr.themes.sizes.radius_lg,
    text_size=gr.themes.sizes.text_md,
    font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui", "sans-serif"],
    font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "ui-monospace", "monospace"],
).set(
    body_background_fill="#f7f9fc",
    body_background_fill_dark="#f7f9fc",
    body_text_color=INK,
    body_text_color_dark=INK,
    body_text_color_subdued="#5b6472",
    body_text_color_subdued_dark="#5b6472",
    background_fill_primary="#ffffff",
    background_fill_primary_dark="#ffffff",
    background_fill_secondary="#f4f7fb",
    background_fill_secondary_dark="#f4f7fb",
    border_color_primary="#e6ebf2",
    border_color_primary_dark="#e6ebf2",
    border_color_accent="#dbe5fb",
    border_color_accent_dark="#dbe5fb",
    block_background_fill="#ffffff",
    block_background_fill_dark="#ffffff",
    block_border_width="1px",
    block_border_color="#e6ebf2",
    block_border_color_dark="#e6ebf2",
    block_label_background_fill="#ffffff",
    block_label_background_fill_dark="#ffffff",
    block_label_text_color="#4b5565",
    block_label_text_color_dark="#4b5565",
    block_label_text_weight="600",
    block_title_text_color="#0b1220",
    block_title_text_color_dark="#0b1220",
    block_title_text_weight="600",
    block_radius="16px",
    block_shadow="0 1px 2px rgba(16,24,40,.04), 0 8px 24px -12px rgba(16,24,40,.10)",
    panel_background_fill="#ffffff",
    panel_background_fill_dark="#ffffff",
    input_background_fill="#ffffff",
    input_background_fill_dark="#ffffff",
    input_placeholder_color="#9aa5b8",
    input_placeholder_color_dark="#9aa5b8",
    input_border_color="#dfe6ef",
    input_border_color_dark="#dfe6ef",
    input_radius="12px",
    button_large_radius="12px",
    button_small_radius="10px",
    button_primary_background_fill=f"linear-gradient(135deg, {BRAND} 0%, #4f46e5 100%)",
    button_primary_background_fill_hover="linear-gradient(135deg, #1d4ed8 0%, #4338ca 100%)",
    button_primary_text_color="#ffffff",
    button_secondary_background_fill="#ffffff",
    button_secondary_border_color="#dfe6ef",
    table_odd_background_fill="#fbfcfe",
    table_odd_background_fill_dark="#fbfcfe",
    table_even_background_fill="#ffffff",
    table_even_background_fill_dark="#ffffff",
    table_border_color="#e6ebf2",
    table_border_color_dark="#e6ebf2",
    link_text_color=BRAND,
    link_text_color_dark=BRAND,
    slider_color=BRAND,
)

# ---------------------------------------------------------------- head scripts
HEAD = """
<meta name="color-scheme" content="light">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<script>
(function () {
  // force the light palette: this product is designed light-theme only
  try { document.documentElement.classList.remove("dark"); } catch (e) {}
  new MutationObserver(function () {
    if (document.documentElement.classList.contains("dark")) {
      document.documentElement.classList.remove("dark");
    }
  }).observe(document.documentElement, { attributes: true, attributeFilter: ["class"] });

  var reduce = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  function countUp(root) {
    (root.matches && root.matches("[data-count]") ? [root] : []).concat(
      Array.prototype.slice.call(root.querySelectorAll ? root.querySelectorAll("[data-count]") : [])
    ).forEach(function (el) {
      if (el.dataset.done) return;
      el.dataset.done = "1";
      var to = parseFloat(el.dataset.count), dec = parseInt(el.dataset.dec || "0", 10);
      if (isNaN(to)) return;
      if (reduce) { el.textContent = to.toFixed(dec); return; }
      var t0 = null, dur = 1100;
      function frame(t) {
        if (t0 === null) t0 = t;
        var p = Math.min(1, (t - t0) / dur), e = 1 - Math.pow(1 - p, 3);
        el.textContent = (to * e).toFixed(dec);
        if (p < 1) requestAnimationFrame(frame);
      }
      requestAnimationFrame(frame);
    });
  }

  var io = null;
  if ("IntersectionObserver" in window) {
    io = new IntersectionObserver(function (entries) {
      entries.forEach(function (en) {
        if (!en.isIntersecting) return;
        en.target.classList.add("in");
        countUp(en.target);
        io.unobserve(en.target);
      });
    }, { threshold: 0.1, rootMargin: "0px 0px -8% 0px" });
  }

  function scan() {
    var nodes = document.querySelectorAll("[data-reveal]:not(.in)");
    for (var i = 0; i < nodes.length; i++) {
      if (io) io.observe(nodes[i]);
      else { nodes[i].classList.add("in"); countUp(nodes[i]); }
    }
  }

  // jump between tabs from the landing-page call-to-action buttons
  function openTab(want, scroll) {
    want = (want || "").toLowerCase().replace(/^#/, "");
    if (!want) return false;
    var tabs = document.querySelectorAll('button[role="tab"], .tab-nav button');
    for (var i = 0; i < tabs.length; i++) {
      if ((tabs[i].textContent || "").toLowerCase().indexOf(want) !== -1) {
        tabs[i].click();
        if (scroll) window.scrollTo({ top: 0, behavior: reduce ? "auto" : "smooth" });
        return true;
      }
    }
    return false;
  }

  document.addEventListener("click", function (ev) {
    var trigger = ev.target.closest ? ev.target.closest("[data-tab]") : null;
    if (!trigger) return;
    var want = trigger.getAttribute("data-tab") || "";
    if (openTab(want, true)) {
      try { history.replaceState(null, "", "#" + want.toLowerCase()); } catch (e) {}
    }
  });

  // a tab is addressable: /#live, /#replay, /#benchmarks
  var pending = (location.hash || "").slice(1);
  if (pending) {
    var tries = 0;
    var timer = setInterval(function () {
      if (openTab(pending, false) || ++tries > 40) clearInterval(timer);
    }, 150);
  }
  window.addEventListener("hashchange", function () { openTab((location.hash || "").slice(1), true); });

  document.addEventListener("DOMContentLoaded", scan);
  window.addEventListener("load", scan);
  new MutationObserver(function () { scan(); }).observe(document.documentElement, { childList: true, subtree: true });
  setInterval(scan, 1200);
})();
</script>
"""

# ---------------------------------------------------------------- stylesheet
CSS = """
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@500;600;700;800&display=swap');

:root{
  --ink:#0b1220; --ink-2:#1f2a37; --muted:#5b6472; --muted-2:#8792a6;
  --line:#e6ebf2; --line-soft:#eef2f7;
  --surface:#ffffff; --surface-2:#f7f9fc; --surface-3:#f1f5fb;
  --brand:#2563eb; --brand-2:#4f46e5; --brand-ink:#1d4ed8; --brand-wash:#eef3ff;
  --accent:#ea580c; --accent-wash:#fff1e8;
  --ok:#0f9d58; --ok-wash:#e8f7ef;
  --sh-1:0 1px 2px rgba(16,24,40,.05);
  --sh-2:0 2px 6px rgba(16,24,40,.05), 0 12px 28px -14px rgba(16,24,40,.16);
  --sh-3:0 10px 20px -8px rgba(16,24,40,.12), 0 30px 60px -28px rgba(29,78,216,.26);
  --ease:cubic-bezier(.22,1,.36,1);
}

/* ------------------------------------------------- light-only lock
   The design is light by definition. A visitor whose OS is in dark mode would
   otherwise inherit Gradio's dark variables (near-white text on our white
   surfaces), so the light values are restated for every dark entry point. */
:root, .dark, :root.dark, .gradio-container, .gradio-container.dark, gradio-app, body{
  color-scheme:light!important;
  --body-text-color:#0b1220!important;
  --body-text-color-subdued:#5b6472!important;
  --body-background-fill:#f7f9fc!important;
  --background-fill-primary:#ffffff!important;
  --background-fill-secondary:#f4f7fb!important;
  --block-background-fill:#ffffff!important;
  --block-label-background-fill:#ffffff!important;
  --block-label-text-color:#4b5565!important;
  --block-title-text-color:#0b1220!important;
  --block-border-color:#e6ebf2!important;
  --border-color-primary:#e6ebf2!important;
  --border-color-accent:#dbe5fb!important;
  --panel-background-fill:#ffffff!important;
  --input-background-fill:#ffffff!important;
  --input-border-color:#dfe6ef!important;
  --input-placeholder-color:#9aa5b8!important;
  --table-odd-background-fill:#fbfcfe!important;
  --table-even-background-fill:#ffffff!important;
  --table-border-color:#e6ebf2!important;
  --link-text-color:#2563eb!important;
  --neutral-950:#0b1220; --neutral-900:#111c2e; --neutral-800:#1f2a37;
  --color-accent-soft:#eef3ff!important;
}
@media (prefers-color-scheme: dark){
  :root, .dark, .gradio-container, gradio-app, body{
    color-scheme:light!important;
    --body-text-color:#0b1220!important;
    --body-text-color-subdued:#5b6472!important;
    --body-background-fill:#f7f9fc!important;
    --background-fill-primary:#ffffff!important;
    --background-fill-secondary:#f4f7fb!important;
    --block-background-fill:#ffffff!important;
    --block-label-text-color:#4b5565!important;
    --block-title-text-color:#0b1220!important;
    --border-color-primary:#e6ebf2!important;
    --input-background-fill:#ffffff!important;
  }
}
/* our own typography never relies on an inherited variable */
.gradio-container h1, .gradio-container h2, .gradio-container h3, .gradio-container h4,
.aa-hero h1, .aa-head h2, .aa-card h3, .aa-step h3, .aa-ph h3, .aa-brand, .prose, .prose p,
.prose li, .prose td, .prose th, .table-wrap tbody td{color:var(--ink);}
.aa-hero h1 .aa-grad{color:transparent;}
.prose p, .prose li{color:var(--ink-2);}

/* ------------------------------------------------- shell + animated backdrop */
html,body{background:var(--surface-2)!important;}
.gradio-container{
  /* width + min-width keep Gradio's flex shell from sizing to our widest child */
  width:100%!important; min-width:0!important; overflow-x:clip;
  max-width:1280px!important; margin:0 auto!important; padding:0 20px 64px!important;
  color:var(--ink); position:relative; z-index:1;
}
.gradio-container::before{
  content:""; position:fixed; inset:0; z-index:-2; pointer-events:none;
  background:
    radial-gradient(42rem 28rem at 12% -6%, rgba(37,99,235,.13), transparent 62%),
    radial-gradient(38rem 26rem at 92% 2%, rgba(79,70,229,.12), transparent 60%),
    radial-gradient(34rem 24rem at 60% 42%, rgba(234,88,12,.07), transparent 62%),
    linear-gradient(180deg,#f9fbfe 0%,#f5f8fc 46%,#f7f9fc 100%);
  animation:aa-drift 34s var(--ease) infinite alternate;
}
.gradio-container::after{
  content:""; position:fixed; inset:0; z-index:-1; pointer-events:none; opacity:.5;
  background-image:linear-gradient(rgba(11,18,32,.035) 1px,transparent 1px),
                   linear-gradient(90deg,rgba(11,18,32,.035) 1px,transparent 1px);
  background-size:52px 52px;
  mask-image:radial-gradient(120% 70% at 50% 0%,#000 8%,transparent 72%);
  -webkit-mask-image:radial-gradient(120% 70% at 50% 0%,#000 8%,transparent 72%);
}
@keyframes aa-drift{
  0%{background-position:0% 0%,100% 0%,50% 50%,0 0; filter:saturate(1)}
  50%{background-position:8% 4%,88% 6%,44% 56%,0 0; filter:saturate(1.08)}
  100%{background-position:-6% 6%,104% -4%,56% 44%,0 0; filter:saturate(1)}
}
footer, .built-with, a.built-with{display:none!important;}

/* ------------------------------------------------- typography */
h1,h2,h3,h4,.aa-display{font-family:'Plus Jakarta Sans',Inter,system-ui,sans-serif!important;letter-spacing:-.022em;}
.aa-eyebrow{
  display:inline-flex; align-items:center; gap:8px; font-size:12px; font-weight:700;
  letter-spacing:.1em; text-transform:uppercase; color:var(--brand-ink);
  background:var(--brand-wash); border:1px solid #dbe5fb; padding:7px 13px; border-radius:999px;
}
.aa-dot{width:7px;height:7px;border-radius:50%;background:var(--ok);position:relative;}
.aa-dot::after{content:"";position:absolute;inset:-5px;border-radius:50%;border:2px solid rgba(15,157,88,.45);animation:aa-ping 2.1s var(--ease) infinite;}
@keyframes aa-ping{0%{transform:scale(.6);opacity:.9}70%{transform:scale(1.5);opacity:0}100%{opacity:0}}

/* ------------------------------------------------- top navigation */
.aa-nav{
  position:sticky; top:0; z-index:40; display:flex; align-items:center; gap:18px;
  margin:12px 0 16px; padding:12px 18px;
  background:rgba(255,255,255,.88); backdrop-filter:blur(16px) saturate(170%);
  -webkit-backdrop-filter:blur(16px) saturate(170%);
  border:1px solid #e3e9f2; border-radius:16px;
  box-shadow:0 1px 2px rgba(16,24,40,.04), 0 12px 28px -20px rgba(16,24,40,.45);
  animation:aa-slide-down .7s var(--ease) both;
}
@keyframes aa-slide-down{from{opacity:0;transform:translateY(-14px)}to{opacity:1;transform:none}}
.aa-brand{display:flex;align-items:center;gap:11px;font-weight:800;font-size:16.5px;letter-spacing:-.02em;}
.aa-mark{
  width:34px;height:34px;flex:0 0 34px;border-radius:11px;display:grid;place-items:center;color:#fff;
  background:linear-gradient(140deg,var(--brand),var(--brand-2));
  box-shadow:0 6px 16px -6px rgba(37,99,235,.65), inset 0 1px 0 rgba(255,255,255,.35);
  animation:aa-bob 6s var(--ease) infinite;
}
@keyframes aa-bob{0%,100%{transform:translateY(0) rotate(0)}50%{transform:translateY(-3px) rotate(-3deg)}}
.aa-brand small{display:block;font-weight:500;font-size:11.5px;color:var(--muted-2);letter-spacing:0;}
.aa-nav-links{margin-left:auto;display:flex;align-items:center;gap:7px;flex-wrap:wrap;}
.aa-chip{
  font-size:12.5px;font-weight:600;color:var(--ink-2);background:var(--surface);
  border:1px solid var(--line);padding:7px 12px;border-radius:999px;cursor:pointer;
  transition:all .22s var(--ease);
}
.aa-chip:hover{color:var(--brand-ink);border-color:#c7d7fb;background:var(--brand-wash);transform:translateY(-1px);box-shadow:var(--sh-1);}
.aa-chip--ghost{background:transparent;}
.aa-chip--mono{font-family:'JetBrains Mono',monospace;font-size:11.5px;color:var(--muted);}

/* ------------------------------------------------- tabs */
.tab-nav, .tab-container{border:0!important;gap:6px!important;margin:2px 0 18px!important;}
.tab-nav button, button[role="tab"]{
  border:1px solid transparent!important;border-radius:11px!important;
  padding:9px 16px!important;font-weight:600!important;font-size:14px!important;
  color:var(--muted)!important;background:transparent!important;
  transition:all .22s var(--ease)!important;
}
.tab-nav button:hover, button[role="tab"]:hover{color:var(--ink)!important;background:rgba(255,255,255,.8)!important;}
.tab-nav button.selected, button[role="tab"][aria-selected="true"]{
  color:var(--brand-ink)!important;background:#fff!important;border-color:#dbe5fb!important;
  box-shadow:var(--sh-1)!important;
}

/* ------------------------------------------------- hero */
.aa-hero{position:relative;padding:54px 0 10px;text-align:center;overflow:hidden;}
.aa-hero h1{
  font-size:clamp(33px,4.8vw,58px);line-height:1.06;font-weight:800;margin:20px auto 0;max-width:26ch;
}
.aa-grad{
  background:linear-gradient(100deg,#1d4ed8 0%,#4f46e5 30%,#7c3aed 55%,#2563eb 100%);
  background-size:220% 100%; -webkit-background-clip:text; background-clip:text; color:transparent;
  animation:aa-sheen 9s linear infinite;
}
@keyframes aa-sheen{0%{background-position:0% 50%}100%{background-position:200% 50%}}
.aa-sub{max-width:62ch;margin:20px auto 0;font-size:clamp(15px,1.4vw,18px);line-height:1.62;color:var(--muted);}
.aa-cta{display:flex;gap:12px;justify-content:center;flex-wrap:wrap;margin:30px 0 8px;}
.aa-btn{
  position:relative;overflow:hidden;display:inline-flex;align-items:center;gap:9px;
  padding:13px 22px;border-radius:13px;font-weight:700;font-size:14.5px;cursor:pointer;
  border:1px solid transparent;transition:transform .22s var(--ease),box-shadow .22s var(--ease);
}
.aa-btn--primary{color:#fff;background:linear-gradient(135deg,var(--brand),var(--brand-2));box-shadow:var(--sh-3);}
.aa-btn--primary::after{
  content:"";position:absolute;top:0;bottom:0;width:38%;left:-50%;
  background:linear-gradient(90deg,transparent,rgba(255,255,255,.42),transparent);
  transform:skewX(-18deg);animation:aa-sweep 3.6s var(--ease) infinite;
}
@keyframes aa-sweep{0%{left:-60%}55%,100%{left:130%}}
.aa-btn--ghost{background:#fff;border-color:var(--line);color:var(--ink-2);box-shadow:var(--sh-1);}
.aa-btn:hover{transform:translateY(-2px);}
.aa-btn--ghost:hover{border-color:#c7d7fb;color:var(--brand-ink);}
.aa-meta{font-size:12.5px;color:var(--muted-2);margin-top:4px;}
.aa-meta b{color:var(--ink-2);font-weight:650;}

/* hero preview card */
.aa-stage{position:relative;margin:38px auto 0;max-width:940px;}
.aa-stage-card{
  position:relative;border-radius:20px;border:1px solid var(--line);background:#fff;
  box-shadow:var(--sh-2);padding:12px;animation:aa-rise 1s var(--ease) both .12s;
}
@keyframes aa-rise{from{opacity:0;transform:translateY(26px) scale(.985)}to{opacity:1;transform:none}}
.aa-stage-bar{display:flex;align-items:center;gap:8px;padding:4px 8px 12px;}
.aa-tl{width:10px;height:10px;border-radius:50%;background:#e4e9f1;}
.aa-stage-bar span.aa-path{
  margin-left:8px;font-family:'JetBrains Mono',monospace;font-size:11.5px;color:var(--muted-2);
}
.aa-live{
  margin-left:auto;display:inline-flex;align-items:center;gap:7px;font-size:11.5px;font-weight:700;
  color:#b42318;background:#fef3f2;border:1px solid #fee4e2;padding:4px 10px;border-radius:999px;
}
.aa-live i{width:6px;height:6px;border-radius:50%;background:#f04438;animation:aa-blink 1.3s steps(2,end) infinite;}
@keyframes aa-blink{50%{opacity:.25}}
.aa-float{
  position:absolute;background:rgba(255,255,255,.92);border:1px solid var(--line);
  border-radius:13px;padding:11px 14px;box-shadow:var(--sh-2);backdrop-filter:blur(8px);
  font-size:12.5px;font-weight:600;color:var(--ink-2);animation:aa-float 7s var(--ease) infinite;
}
.aa-float small{display:block;font-weight:500;color:var(--muted-2);font-size:11px;margin-top:2px;}
.aa-float--a{left:-34px;top:72%;animation-delay:.3s;}
.aa-float--b{right:-34px;top:13%;animation-delay:1.5s;}
@keyframes aa-float{0%,100%{transform:translateY(0)}50%{transform:translateY(-11px)}}
@media (max-width:1180px){.aa-float{display:none}}

/* ------------------------------------------------- generic sections */
.aa-section{margin:76px 0 0;}
.aa-head{text-align:center;max-width:70ch;margin:0 auto 34px;}
.aa-head h2{font-size:clamp(25px,3vw,38px);font-weight:800;margin:14px 0 0;}
.aa-head p{color:var(--muted);font-size:15.5px;line-height:1.62;margin:12px 0 0;}
.aa-grid{display:grid;gap:16px;}
.aa-g3{grid-template-columns:repeat(3,minmax(0,1fr));}
.aa-g4{grid-template-columns:repeat(4,minmax(0,1fr));}
.aa-g2{grid-template-columns:repeat(2,minmax(0,1fr));}
@media (max-width:1040px){.aa-g4{grid-template-columns:repeat(2,minmax(0,1fr))}.aa-g3{grid-template-columns:repeat(2,minmax(0,1fr))}}
@media (max-width:720px){.aa-g4,.aa-g3,.aa-g2{grid-template-columns:1fr}}

.aa-card{
  position:relative;background:#fff;border:1px solid var(--line);border-radius:18px;
  padding:22px;box-shadow:var(--sh-1);overflow:hidden;
  transition:transform .3s var(--ease),box-shadow .3s var(--ease),border-color .3s var(--ease);
}
.aa-card::before{
  content:"";position:absolute;inset:0;border-radius:inherit;opacity:0;
  background:radial-gradient(28rem 14rem at 20% -10%,rgba(37,99,235,.10),transparent 70%);
  transition:opacity .35s var(--ease);
}
.aa-card:hover{transform:translateY(-5px);box-shadow:var(--sh-2);border-color:#d7e2f6;}
.aa-card:hover::before{opacity:1;}
.aa-card > *{position:relative;}
.aa-ico{
  width:42px;height:42px;border-radius:12px;display:grid;place-items:center;margin-bottom:14px;
  background:var(--brand-wash);color:var(--brand-ink);border:1px solid #dbe5fb;
  transition:transform .35s var(--ease);
}
.aa-card:hover .aa-ico{transform:scale(1.08) rotate(-5deg);}
.aa-ico--accent{background:var(--accent-wash);color:#c2410c;border-color:#fed7aa;}
.aa-ico--ok{background:var(--ok-wash);color:#0a7a45;border-color:#c6ebd7;}
.aa-card h3{font-size:16.5px;font-weight:700;margin:0 0 7px;}
.aa-card p{font-size:13.8px;line-height:1.62;color:var(--muted);margin:0;}

/* stat tiles */
.aa-stat{text-align:left;padding:24px;}
.aa-stat .aa-num{
  font-family:'Plus Jakarta Sans',sans-serif;font-size:clamp(30px,3.6vw,42px);font-weight:800;
  letter-spacing:-.03em;line-height:1;color:var(--ink);display:flex;align-items:baseline;gap:3px;
}
.aa-stat .aa-unit{font-size:19px;font-weight:700;color:var(--muted-2);}
.aa-stat .aa-k{font-size:13px;font-weight:650;color:var(--ink-2);margin-top:11px;}
.aa-stat .aa-d{font-size:12.3px;color:var(--muted-2);margin-top:4px;line-height:1.5;}
.aa-trend{
  display:inline-flex;align-items:center;gap:5px;font-size:11.5px;font-weight:700;
  color:#0a7a45;background:var(--ok-wash);border:1px solid #c6ebd7;padding:3px 9px;border-radius:999px;margin-top:12px;
}

/* comparison bars */
.aa-bars{display:flex;flex-direction:column;gap:17px;}
.aa-bar-row{display:grid;grid-template-columns:168px 1fr 62px;align-items:center;gap:14px;font-size:13px;}
.aa-bar-row span.aa-lab{color:var(--ink-2);font-weight:600;}
.aa-track{height:11px;border-radius:999px;background:var(--surface-3);overflow:hidden;position:relative;}
.aa-fill{
  height:100%;border-radius:999px;width:0;
  transition:width 1.25s var(--ease);
}
.in .aa-fill{width:var(--w);}
.aa-fill--base{background:linear-gradient(90deg,#fdba74,var(--accent));}
.aa-fill--ours{background:linear-gradient(90deg,#60a5fa,var(--brand-2));}
.aa-val{font-family:'JetBrains Mono',monospace;font-size:12.5px;font-weight:600;color:var(--ink-2);text-align:right;}
.aa-legend{display:flex;gap:18px;justify-content:center;margin-top:22px;font-size:12.5px;color:var(--muted);}
.aa-legend i{width:10px;height:10px;border-radius:3px;display:inline-block;margin-right:7px;}

/* steps */
.aa-steps{counter-reset:s;display:grid;gap:16px;grid-template-columns:repeat(3,minmax(0,1fr));}
@media (max-width:860px){.aa-steps{grid-template-columns:1fr}}
.aa-step{position:relative;background:#fff;border:1px solid var(--line);border-radius:18px;padding:24px;box-shadow:var(--sh-1);
  transition:transform .3s var(--ease),box-shadow .3s var(--ease);}
.aa-step:hover{transform:translateY(-4px);box-shadow:var(--sh-2);}
.aa-step::after{counter-increment:s;content:"0" counter(s);
  position:absolute;top:14px;right:18px;font-family:'Plus Jakarta Sans',sans-serif;font-size:34px;font-weight:800;
  color:#eef2f9;letter-spacing:-.04em;}
.aa-step h3{font-size:16px;font-weight:700;margin:0 0 8px;}
.aa-step p{font-size:13.6px;line-height:1.62;color:var(--muted);margin:0;}
.aa-step code{font-family:'JetBrains Mono',monospace;font-size:12px;background:var(--surface-3);padding:2px 6px;border-radius:6px;color:var(--brand-ink);}

/* tech marquee */
.aa-marquee{position:relative;overflow:hidden;max-width:100%;contain:content;margin-top:30px;
  mask-image:linear-gradient(90deg,transparent,#000 12%,#000 88%,transparent);
  -webkit-mask-image:linear-gradient(90deg,transparent,#000 12%,#000 88%,transparent);}
.aa-track-m{display:flex;gap:12px;width:max-content;animation:aa-scroll 30s linear infinite;}
.aa-marquee:hover .aa-track-m{animation-play-state:paused;}
@keyframes aa-scroll{from{transform:translateX(0)}to{transform:translateX(-50%)}}
.aa-pill{
  display:inline-flex;align-items:center;gap:8px;white-space:nowrap;background:#fff;border:1px solid var(--line);
  border-radius:999px;padding:9px 16px;font-size:12.8px;font-weight:600;color:var(--ink-2);box-shadow:var(--sh-1);
}
.aa-pill b{color:var(--brand-ink);font-weight:700;}

/* quote / callout */
.aa-callout{
  background:linear-gradient(135deg,#0b1220 0%,#15203a 52%,#1d2b52 100%);
  color:#fff;border-radius:22px;padding:42px;position:relative;overflow:hidden;box-shadow:var(--sh-3);
}
.aa-callout::before{
  content:"";position:absolute;inset:-40% -10% auto auto;width:30rem;height:30rem;border-radius:50%;
  background:radial-gradient(circle,rgba(37,99,235,.45),transparent 62%);animation:aa-float 11s var(--ease) infinite;
}
.aa-callout h2{font-size:clamp(23px,2.6vw,33px);font-weight:800;margin:0 0 14px;position:relative;color:#fff!important;}
.aa-callout p{position:relative;color:#c3cde0!important;font-size:15px;line-height:1.68;margin:0;max-width:66ch;}
.aa-callout .aa-cta{justify-content:flex-start;margin-top:26px;}
.aa-callout .aa-btn--ghost{background:rgba(255,255,255,.08);border-color:rgba(255,255,255,.22);color:#fff;}
.aa-callout .aa-btn--ghost:hover{background:rgba(255,255,255,.16);color:#fff;}

/* footer */
.aa-foot{margin-top:72px;padding-top:26px;border-top:1px solid var(--line);
  display:flex;gap:16px;flex-wrap:wrap;align-items:center;font-size:12.8px;color:var(--muted-2);}
.aa-foot .aa-sp{margin-left:auto;display:flex;gap:16px;}

/* raw HTML blocks must not grow their own scrollbar: Gradio gives every .block
   overflow:auto, which otherwise boxes the landing page inside a scroll area */
/* gradio stamps elem_classes on both the .block and the inner .prose wrapper,
   so the reset names those wrappers only — never our own markup inside them */
.aa-raw.block, .aa-raw.prose, .aa-raw > .wrap, .aa-raw .html-container{
  overflow:visible!important; max-height:none!important; height:auto!important;
  background:transparent!important; border:0!important; box-shadow:none!important; padding:0!important;
}

/* ------------------------------------------------- app panels */
.aa-panel{
  background:rgba(255,255,255,.72)!important;border:1px solid var(--line)!important;border-radius:20px!important;
  padding:20px!important;box-shadow:var(--sh-1)!important;backdrop-filter:blur(8px);
  animation:aa-rise .7s var(--ease) both;
}
.aa-ph{display:flex;align-items:flex-start;gap:13px;margin-bottom:4px;}
.aa-ph-ico{width:38px;height:38px;flex:0 0 38px;border-radius:11px;display:grid;place-items:center;
  background:var(--brand-wash);color:var(--brand-ink);border:1px solid #dbe5fb;}
.aa-ph h3{margin:0;font-size:16px;font-weight:700;letter-spacing:-.015em;}
.aa-ph p{margin:3px 0 0;font-size:13.2px;color:var(--muted);line-height:1.55;}
.aa-ph .aa-tag{margin-left:auto;font-size:11px;font-weight:700;letter-spacing:.06em;text-transform:uppercase;
  color:var(--muted);background:var(--surface-3);border:1px solid var(--line);padding:5px 10px;border-radius:999px;white-space:nowrap;}

/* run button */
#aa-run button, .aa-run button{
  font-size:15px!important;font-weight:700!important;padding:14px 22px!important;
  box-shadow:var(--sh-3)!important;position:relative;overflow:hidden;
  transition:transform .2s var(--ease),box-shadow .2s var(--ease)!important;
}
#aa-run button:hover, .aa-run button:hover{transform:translateY(-2px);}
#aa-run button::after, .aa-run button::after{
  content:"";position:absolute;top:0;bottom:0;left:-60%;width:36%;
  background:linear-gradient(90deg,transparent,rgba(255,255,255,.38),transparent);
  transform:skewX(-18deg);animation:aa-sweep 3.8s var(--ease) infinite;
}

/* gradio block polish */
.block.padded{padding:14px!important;}
label span[data-testid="block-info"], .block > label > span{font-weight:600!important;font-size:12.8px!important;color:#4b5565!important;}
input, textarea, select, .wrap input{font-size:14px!important;}
input:focus, textarea:focus, .wrap:focus-within{
  border-color:#9cc0fb!important;box-shadow:0 0 0 4px rgba(37,99,235,.12)!important;
}
.block{transition:box-shadow .3s var(--ease),border-color .3s var(--ease);}
.plot, .plot-container, .js-plotly-plot, .image-container{border-radius:14px!important;overflow:hidden;}
.table-wrap, .gradio-dataframe{border-radius:14px!important;border-color:var(--line)!important;}
.table-wrap thead th, table thead th{
  background:var(--surface-3)!important;font-size:11.6px!important;font-weight:700!important;
  text-transform:uppercase;letter-spacing:.055em;color:#4b5565!important;border-color:var(--line)!important;
}
.table-wrap tbody td, table tbody td{font-size:13px!important;border-color:var(--line-soft)!important;}
.table-wrap tbody tr{transition:background .18s var(--ease);}
.table-wrap tbody tr:hover{background:var(--brand-wash)!important;}
.thumbnail-item, .grid-wrap .thumbnail-item{border-radius:12px!important;overflow:hidden;border-color:var(--line)!important;
  transition:transform .28s var(--ease),box-shadow .28s var(--ease)!important;}
.thumbnail-item:hover{transform:translateY(-3px) scale(1.012);box-shadow:var(--sh-2)!important;z-index:3;}
.gallery-item .caption, .caption{font-size:11.8px!important;color:var(--muted)!important;}
.prose{font-size:14.2px;line-height:1.68;color:var(--ink-2);}
.prose h2, .prose h3{font-weight:700;}
.prose table{font-size:13px;border-radius:12px;overflow:hidden;}
.prose table th{background:var(--surface-3);}
.prose strong{color:var(--ink);}
/* inline code picks up a dark fill from Gradio's own variables */
.gradio-container code, .prose code, .aa-summary code{
  background:var(--surface-3)!important; color:var(--brand-ink)!important;
  border:1px solid var(--line-soft)!important; border-radius:6px; padding:1px 6px;
  font-family:'JetBrains Mono',monospace; font-size:.9em;
}
.gradio-container pre, .prose pre{background:var(--surface-3)!important; border:1px solid var(--line)!important;
  border-radius:10px; color:var(--ink-2)!important;}
.gradio-container pre code, .prose pre code{background:transparent!important; border:0!important; color:var(--ink-2)!important;}
.aa-summary{min-height:26px;}
/* the file already carries its own title, which the panel header states */
.aa-md-flush .prose > h1:first-child, .aa-md-flush h1:first-child{display:none;}
.aa-md-flush .prose > p:last-child{color:var(--muted-2);font-size:12.6px;line-height:1.6;}
.aa-summary .prose p:first-child{
  background:linear-gradient(90deg,var(--brand-wash),transparent);border-left:3px solid var(--brand);
  padding:11px 14px;border-radius:0 10px 10px 0;margin:0 0 10px;
}
/* progress / loading shimmer */
.progress-text, .generating{border-radius:999px!important;}
.progress-bar, .generating{background-image:linear-gradient(90deg,rgba(37,99,235,.12),rgba(79,70,229,.22),rgba(37,99,235,.12))!important;
  background-size:200% 100%!important;animation:aa-shimmer 1.4s linear infinite!important;}
@keyframes aa-shimmer{from{background-position:200% 0}to{background-position:-200% 0}}

@media (prefers-reduced-motion: reduce){
  *,*::before,*::after{animation:none!important;transition-duration:.01ms!important;}
  [data-reveal]{opacity:1!important;transform:none!important;}
  .in .aa-fill{transition:none;}
}

/* ------------------------------------------------- narrow screens */
@media (max-width:760px){
  .gradio-container{padding:0 14px 44px!important;}
  .aa-nav{margin:8px 0 12px;padding:11px 13px;flex-wrap:wrap;gap:10px;border-radius:14px;}
  .aa-brand small{display:none;}
  .aa-nav-links{margin-left:auto;gap:6px;}
  .aa-chip--mono{display:none;}
  .aa-hero{padding:30px 0 0;}
  .aa-section{margin:48px 0 0;}
  .aa-cta{flex-direction:column;align-items:stretch;}
  .aa-btn{justify-content:center;}
  .aa-stage-card{padding:8px;}
  .aa-bar-row{grid-template-columns:1fr auto;grid-template-areas:"lab val" "track track";row-gap:7px;}
  .aa-bar-row .aa-lab{grid-area:lab;}
  .aa-bar-row .aa-val{grid-area:val;}
  .aa-bar-row .aa-track{grid-area:track;}
  .aa-callout{padding:26px;border-radius:18px;}
  .aa-legend{flex-direction:column;gap:8px;align-items:center;}
  .aa-foot{flex-direction:column;align-items:flex-start;gap:10px;}
  .aa-foot .aa-sp{margin-left:0;flex-wrap:wrap;gap:10px;}
  .aa-panel{padding:14px!important;border-radius:16px!important;}
  .aa-ph .aa-tag{display:none;}
}

/* reveal-on-scroll */
[data-reveal]{opacity:0;transform:translateY(20px);
  transition:opacity .75s var(--ease),transform .75s var(--ease);transition-delay:var(--d,0s);}
[data-reveal].in{opacity:1;transform:none;}
"""


# ---------------------------------------------------------------- icon helpers
def _svg(path, size=20):
    return (f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
            f'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">{path}</svg>')


ICONS = {
    "target": _svg('<circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="4.5"/><circle cx="12" cy="12" r="1"/>'),
    "crop": _svg('<path d="M4 4v12a2 2 0 0 0 2 2h12"/><path d="M20 20V8a2 2 0 0 0-2-2H6"/>'),
    "clock": _svg('<circle cx="12" cy="12" r="9"/><path d="M12 7v5l3.2 2"/>'),
    "text": _svg('<path d="M4 7h16M4 12h10M4 17h7"/>'),
    "chart": _svg('<path d="M4 19V5"/><path d="M4 19h16"/><path d="M8 16l3.5-5 3 3L20 7"/>'),
    "shield": _svg('<path d="M12 3l7 3v6c0 4.2-2.9 7.8-7 9-4.1-1.2-7-4.8-7-9V6z"/><path d="M9.2 12.2l2 2 3.6-3.9"/>'),
    "play": _svg('<circle cx="12" cy="12" r="9"/><path d="M10 8.6l5.2 3.4L10 15.4z"/>'),
    "layers": _svg('<path d="M12 3l8 4.5-8 4.5-8-4.5z"/><path d="M4 12l8 4.5 8-4.5"/><path d="M4 16.5L12 21l8-4.5"/>'),
    "grid": _svg('<rect x="3.5" y="3.5" width="7" height="7" rx="1.6"/><rect x="13.5" y="3.5" width="7" height="7" rx="1.6"/><rect x="3.5" y="13.5" width="7" height="7" rx="1.6"/><rect x="13.5" y="13.5" width="7" height="7" rx="1.6"/>'),
    "bolt": _svg('<path d="M13 3L5.5 13.5H11l-1 7.5L18.5 10H13z"/>'),
    "eye": _svg('<path d="M2.5 12S6 5.8 12 5.8 21.5 12 21.5 12 18 18.2 12 18.2 2.5 12 2.5 12z"/><circle cx="12" cy="12" r="3"/>'),
    "cpu": _svg('<rect x="6" y="6" width="12" height="12" rx="2.4"/><path d="M10 2.5v3M14 2.5v3M10 18.5v3M14 18.5v3M2.5 10h3M2.5 14h3M18.5 10h3M18.5 14h3"/>'),
}


# ---------------------------------------------------------------- landing page
def _mark(size=20):
    return _svg('<path d="M12 3l7.5 3.4v5.6c0 4.3-3.1 8-7.5 9-4.4-1-7.5-4.7-7.5-9V6.4z"/>'
                '<circle cx="12" cy="11.6" r="2.6"/><path d="M12 14.2v3.4"/>', size)


NAV = f"""
<div class="aa-nav">
  <div class="aa-brand">
    <span class="aa-mark">{_mark(19)}</span>
    <span>AnyAnomaly<small>object-centric context · research demo</small></span>
  </div>
  <div class="aa-nav-links">
    <span class="aa-chip aa-chip--mono">Qwen2.5-VL-3B</span>
    <span class="aa-chip" data-tab="live">Live analysis</span>
    <span class="aa-chip" data-tab="replay">Replay</span>
    <span class="aa-chip" data-tab="benchmark">Benchmarks</span>
    <span class="aa-chip aa-chip--ghost" data-tab="overview">Overview</span>
  </div>
</div>
"""

_STAGE = """
<svg viewBox="0 0 900 420" width="100%" style="display:block;border-radius:14px;background:
     linear-gradient(170deg,#eef3fb 0%,#e6edf8 48%,#eaf0f9 100%)">
  <defs>
    <linearGradient id="aaSpark" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0" stop-color="#60a5fa"/><stop offset="1" stop-color="#4f46e5"/>
    </linearGradient>
    <linearGradient id="aaSparkB" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0" stop-color="#fdba74"/><stop offset="1" stop-color="#ea580c"/>
    </linearGradient>
    <linearGradient id="aaScan" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0" stop-color="#2563eb" stop-opacity="0"/>
      <stop offset="1" stop-color="#2563eb" stop-opacity=".30"/>
    </linearGradient>
    <linearGradient id="aaBandG" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0" stop-color="#94a3b8" stop-opacity=".30"/>
      <stop offset="1" stop-color="#94a3b8" stop-opacity=".10"/>
    </linearGradient>
  </defs>

  <!-- scene: a stylised walkway -->
  <g opacity=".5" stroke="#b7c4d8" stroke-width="1.2" fill="none">
    <path d="M0 300 L900 258"/><path d="M0 348 L900 322"/>
    <path d="M120 420 L300 236"/><path d="M420 420 L470 236"/><path d="M760 420 L640 236"/>
  </g>
  <rect x="0" y="236" width="900" height="2" fill="#aebbd0" opacity=".55"/>

  <!-- pedestrians (normal) -->
  <g fill="#9aa8bf" opacity=".85">
    <g><circle cx="215" cy="296" r="7"/><rect x="208" y="304" width="14" height="26" rx="6"/></g>
    <g><circle cx="300" cy="312" r="8"/><rect x="292" y="321" width="16" height="29" rx="6.5"/></g>
    <g><circle cx="700" cy="302" r="7.5"/><rect x="692" y="310" width="15" height="27" rx="6"/></g>
  </g>

  <!-- the anomaly: a car on the walkway -->
  <g>
    <rect x="452" y="296" width="118" height="34" rx="9" fill="#5b6a85"/>
    <path d="M470 296 l15-16 h50 l17 16 z" fill="#6d7d99"/>
    <circle cx="482" cy="332" r="8.5" fill="#2b3547"/><circle cx="545" cy="332" r="8.5" fill="#2b3547"/>
  </g>

  <!-- object-centric crop box, drawn then held -->
  <g>
    <rect x="440" y="266" width="146" height="82" rx="6" fill="none" stroke="#2563eb" stroke-width="2.4"
          stroke-dasharray="470" stroke-dashoffset="470">
      <animate attributeName="stroke-dashoffset" from="470" to="0" dur="1.5s" begin="0.4s" fill="freeze"/>
    </rect>
    <g opacity="0">
      <animate attributeName="opacity" from="0" to="1" dur=".45s" begin="1.8s" fill="freeze"/>
      <rect x="440" y="243" width="150" height="22" rx="6" fill="#2563eb"/>
      <text x="449" y="258.5" font-family="Inter,sans-serif" font-size="12.5" font-weight="700" fill="#fff">car · 0.94</text>
      <rect x="434" y="260" width="6" height="6" fill="#2563eb"/><rect x="586" y="260" width="6" height="6" fill="#2563eb"/>
      <rect x="434" y="342" width="6" height="6" fill="#2563eb"/><rect x="586" y="342" width="6" height="6" fill="#2563eb"/>
    </g>
  </g>
  <!-- a second, low-confidence track -->
  <g opacity="0"><animate attributeName="opacity" from="0" to=".75" dur=".5s" begin="2.3s" fill="freeze"/>
    <rect x="282" y="298" width="38" height="58" rx="5" fill="none" stroke="#94a3b8" stroke-width="1.8" stroke-dasharray="4 4"/>
    <text x="282" y="292" font-family="Inter,sans-serif" font-size="11" font-weight="600" fill="#64748b">person</text>
  </g>

  <!-- sweeping scan line -->
  <g>
    <rect x="0" y="236" width="150" height="184" fill="url(#aaScan)">
      <animate attributeName="x" from="-150" to="900" dur="4.4s" repeatCount="indefinite"/>
    </rect>
  </g>

  <!-- score strip -->
  <g transform="translate(0,16)">
    <rect x="28" y="40" width="844" height="150" rx="12" fill="#ffffff" opacity=".92"/>
    <text x="46" y="64" font-family="Inter,sans-serif" font-size="11.5" font-weight="700" fill="#5b6472"
          letter-spacing="1.1">ANOMALY SCORE / FRAME</text>
    <rect x="556" y="74" width="196" height="104" fill="url(#aaBandG)"/>
    <text x="560" y="88" font-family="Inter,sans-serif" font-size="10.5" font-weight="600" fill="#64748b">ground truth</text>
    <!-- baseline: stays flat, misses the car -->
    <path d="M46 162 C140 158 220 164 300 156 C400 148 470 150 556 142 C640 134 700 150 760 146 C810 143 840 150 854 148"
          fill="none" stroke="url(#aaSparkB)" stroke-width="2.6" stroke-linecap="round"
          stroke-dasharray="1100" stroke-dashoffset="1100">
      <animate attributeName="stroke-dashoffset" from="1100" to="0" dur="2.6s" begin="0.6s" fill="freeze"/>
    </path>
    <!-- ours: spikes over the labelled window -->
    <path d="M46 166 C150 162 250 166 340 160 C430 154 500 150 556 96 C610 84 680 86 748 92 C800 98 836 150 854 156"
          fill="none" stroke="url(#aaSpark)" stroke-width="3" stroke-linecap="round"
          stroke-dasharray="1150" stroke-dashoffset="1150">
      <animate attributeName="stroke-dashoffset" from="1150" to="0" dur="2.6s" begin="0.9s" fill="freeze"/>
    </path>
    <g opacity="0"><animate attributeName="opacity" from="0" to="1" dur=".5s" begin="3.2s" fill="freeze"/>
      <circle cx="650" cy="86" r="5" fill="#4f46e5"/><circle cx="650" cy="86" r="10" fill="#4f46e5" opacity=".18"/>
      <text x="666" y="83" font-family="Inter,sans-serif" font-size="11.5" font-weight="700" fill="#1d4ed8">detected</text>
    </g>
  </g>
</svg>
"""

HERO = f"""
<div class="aa-hero">
  <div data-reveal>
    <span class="aa-eyebrow"><span class="aa-dot"></span>Customisable video anomaly detection</span>
  </div>
  <h1 data-reveal style="--d:.06s">Describe the event.<br><span class="aa-grad">See exactly when it happens.</span></h1>
  <p class="aa-sub" data-reveal style="--d:.12s">
    AnyAnomaly scores any video against an event you type in plain language — no retraining, no labels.
    This demo runs the paper's method and our object-centric context side by side, so you can watch
    where the original misses and why the fix works.
  </p>
  <div class="aa-cta" data-reveal style="--d:.18s">
    <span class="aa-btn aa-btn--primary" data-tab="live">{ICONS['play']} Run the live demo</span>
    <span class="aa-btn aa-btn--ghost" data-tab="replay">{ICONS['chart']} Replay saved benchmarks</span>
  </div>
  <p class="aa-meta" data-reveal style="--d:.24s">
    <b>+10.4 AUROC</b> on C-ShT · <b>+15.1</b> on small objects · 9 evaluation sets · runs on one consumer GPU
  </p>
  <div class="aa-stage" data-reveal style="--d:.28s">
    <div class="aa-stage-card">
      <div class="aa-stage-bar">
        <i class="aa-tl"></i><i class="aa-tl"></i><i class="aa-tl"></i>
        <span class="aa-path">C-ShT / testing / 01_0136 · event: "car"</span>
        <span class="aa-live"><i></i>LIVE</span>
      </div>
      {_STAGE}
    </div>
    <div class="aa-float aa-float--a">Object-centric crop<small>tracked, then cropped</small></div>
    <div class="aa-float aa-float--b">Baseline missed it<small>grid context, 0.21</small></div>
  </div>
</div>
"""

_FEATURES = [
    ("text", "", "Open-vocabulary events",
     "Type <code>bicycle</code>, <code>running</code> or <code>person falling</code>. "
     "The event is a text prompt, so adding a new class costs one line, not a new training run."),
    ("crop", "", "Object-centric context",
     "Instead of a fixed grid, we track objects and build the context image around each one. "
     "Small and distant objects survive the resize that used to erase them."),
    ("clock", "", "Motion kept intact",
     "Temporal context is sampled along a track rather than the whole frame, so events defined "
     "over time — running, loitering — stay legible to the model."),
    ("shield", "ok", "Honest failure cases",
     "The curated clips include one the fix still gets wrong. Benchmarks report every set, "
     "including the control group where there was little to gain."),
    ("bolt", "accent", "Fits one GPU",
     "Qwen2.5-VL-3B at 4-bit or 8-bit, with tracking cached per video, so a clip scores in "
     "seconds rather than minutes."),
    ("chart", "", "Reproducible numbers",
     "Every figure on this page comes from the saved per-frame scores in the repo — "
     "replay any video and recompute its AUROC yourself."),
]

FEATURES = f"""
<div class="aa-section">
  <div class="aa-head" data-reveal>
    <span class="aa-eyebrow">{ICONS['layers']} What is inside</span>
    <h2>Everything the paper does, plus the part that was breaking</h2>
    <p>The baseline builds context images from a fixed grid. We keep the rest of the pipeline and change
       only what the model is shown — which is where the whole gain comes from.</p>
  </div>
  <div class="aa-grid aa-g3">
""" + "".join(
    f"""    <div class="aa-card" data-reveal style="--d:{0.05 * i:.2f}s">
      <div class="aa-ico{(' aa-ico--' + tone) if tone else ''}">{ICONS[ic]}</div>
      <h3>{title}</h3><p>{body}</p>
    </div>
"""
    for i, (ic, tone, title, body) in enumerate(_FEATURES)
) + """  </div>
</div>
"""

STATS = f"""
<div class="aa-section">
  <div class="aa-head" data-reveal>
    <span class="aa-eyebrow">{ICONS['target']} Measured, not claimed</span>
    <h2>Micro AUROC over the published benchmarks</h2>
    <p>Same model, same fusion weights (0.6 / 0.3 / 0.1), same smoothing. The only change is how the
       context images are built.</p>
  </div>
  <div class="aa-grid aa-g4">
    <div class="aa-card aa-stat" data-reveal>
      <div class="aa-num"><span data-count="84.6" data-dec="1">0.0</span><span class="aa-unit">%</span></div>
      <div class="aa-k">C-ShT, all 11 events</div>
      <div class="aa-d">Baseline 74.2% with the authors' context images.</div>
      <span class="aa-trend">&#9650; +10.4 AUROC</span>
    </div>
    <div class="aa-card aa-stat" data-reveal style="--d:.07s">
      <div class="aa-num"><span data-count="85.1" data-dec="1">0.0</span><span class="aa-unit">%</span></div>
      <div class="aa-k">Small / distant objects</div>
      <div class="aa-d">The failure case the fix targets: 4 events, baseline 70.0%.</div>
      <span class="aa-trend">&#9650; +15.1 AUROC</span>
    </div>
    <div class="aa-card aa-stat" data-reveal style="--d:.14s">
      <div class="aa-num"><span data-count="91.2" data-dec="1">0.0</span><span class="aa-unit">%</span></div>
      <div class="aa-k">UCSD Ped2</div>
      <div class="aa-d">A dataset the original paper never reported, added here.</div>
      <span class="aa-trend">&#9650; +6.8 AUROC</span>
    </div>
    <div class="aa-card aa-stat" data-reveal style="--d:.21s">
      <div class="aa-num"><span data-count="9" data-dec="0">0</span></div>
      <div class="aa-k">Evaluation sets</div>
      <div class="aa-d">Clean, failure-case and stress (low light, noise, low resolution).</div>
      <span class="aa-trend">&#9650; gain in all 9</span>
    </div>
  </div>

  <div class="aa-card" data-reveal style="margin-top:16px;padding:28px">
    <div class="aa-bars">
""" + "".join(
    f"""      <div class="aa-bar-row"><span class="aa-lab">{lab}</span>
        <div class="aa-track"><div class="aa-fill aa-fill--base" style="--w:{b}%"></div></div>
        <span class="aa-val">{b}</span></div>
      <div class="aa-bar-row"><span class="aa-lab" style="color:#8792a6;font-weight:500">&#8627; object-centric</span>
        <div class="aa-track"><div class="aa-fill aa-fill--ours" style="--w:{o}%"></div></div>
        <span class="aa-val" style="color:#1d4ed8">{o}</span></div>
"""
    for lab, b, o in [
        ("C-ShT (11 events)", 74.2, 84.6),
        ("Small objects", 70.0, 85.1),
        ("Motion events", 55.6, 67.2),
        ("UCSD Ped2", 84.4, 91.2),
        ("Ped2, low light", 82.1, 86.7),
    ]
) + """    </div>
    <div class="aa-legend">
      <span><i style="background:linear-gradient(90deg,#fdba74,#ea580c)"></i>baseline (authors' context)</span>
      <span><i style="background:linear-gradient(90deg,#60a5fa,#4f46e5)"></i>improved (object-centric)</span>
    </div>
  </div>
</div>
"""

STEPS = f"""
<div class="aa-section">
  <div class="aa-head" data-reveal>
    <span class="aa-eyebrow">{ICONS['cpu']} How a clip is scored</span>
    <h2>Three stages, one pass over the video</h2>
  </div>
  <div class="aa-steps">
    <div class="aa-step" data-reveal>
      <h3>Track</h3>
      <p>The video is split into <code>24-frame</code> segments. A detector-tracker follows every object
         through them, cached per video so a second run is instant.</p>
    </div>
    <div class="aa-step" data-reveal style="--d:.08s">
      <h3>Build context</h3>
      <p>For each segment we render three views: the key frame, a <b>position</b> image and a
         <b>temporal</b> image — built around the tracked object instead of a fixed grid.</p>
    </div>
    <div class="aa-step" data-reveal style="--d:.16s">
      <h3>Score &amp; fuse</h3>
      <p>Qwen2.5-VL grades each view against your event text. The three scores fuse at
         <code>0.6 / 0.3 / 0.1</code> and smooth into the per-frame curve you see.</p>
    </div>
  </div>
  <div class="aa-marquee" data-reveal>
    <div class="aa-track-m">
""" + "".join(
    f'      <span class="aa-pill"><b>{k}</b> {v}</span>\n' for k, v in
    [("Qwen2.5-VL-3B", "vision-language scoring"), ("YOLO11m", "detection + tracking"),
     ("C-ShT", "11 event types"), ("UCSD Ped2", "added dataset"), ("4-bit / 8-bit", "quantised inference"),
     ("Gradio", "this interface"), ("Qwen2.5-VL-3B", "vision-language scoring"),
     ("YOLO11m", "detection + tracking"), ("C-ShT", "11 event types"), ("UCSD Ped2", "added dataset"),
     ("4-bit / 8-bit", "quantised inference"), ("Gradio", "this interface")]
) + """    </div>
  </div>
</div>
"""

CALLOUT = f"""
<div class="aa-section">
  <div class="aa-callout" data-reveal>
    <h2>Pick a clip and watch the two curves separate</h2>
    <p>The Live tab runs both systems on the same segments in real time: the orange curve is the paper's
       method, blue is ours, and the grey band is the labelled anomaly window. You also see the exact
       images the model was shown and the sentence it wrote for each segment.</p>
    <div class="aa-cta">
      <span class="aa-btn aa-btn--primary" data-tab="live">{ICONS['play']} Open live analysis</span>
      <span class="aa-btn aa-btn--ghost" data-tab="benchmark">{ICONS['grid']} See the full table</span>
    </div>
  </div>
</div>
"""

FOOTER = f"""
<div class="aa-foot">
  <span class="aa-brand" style="font-size:14px">
    <span class="aa-mark" style="width:26px;height:26px;border-radius:9px">{_mark(15)}</span>
    AnyAnomaly
  </span>
  <span>Object-centric context · research demo</span>
  <span class="aa-sp">
    <span>Numbers from <code>results/comparison.md</code></span>
    <span>Qwen2.5-VL-3B · YOLO11m</span>
    <span data-tab="overview" style="cursor:pointer;color:var(--brand-ink);font-weight:650">Back to overview &#8599;</span>
  </span>
</div>
"""

LANDING = HERO + FEATURES + STATS + STEPS + CALLOUT


EMPTY_RUN = ("Nothing scored yet. Choose a clip above and press **Run baseline and improved** — "
             "the curve fills in one 24-frame segment at a time.")
EMPTY_SEG = ("Step through the segments once a run has finished: each one shows the sentence "
             "both systems wrote about the images above.")
EMPTY_REPLAY = ("These runs are already on disk. Pick an evaluation set, an event and a video, "
                "then press **Show saved scores**.")


def panel_head(icon, title, sub, tag=None):
    """Header strip used at the top of each working panel in the app tabs."""
    return (f'<div class="aa-ph"><div class="aa-ph-ico">{ICONS[icon]}</div>'
            f'<div><h3>{title}</h3><p>{sub}</p></div>'
            + (f'<span class="aa-tag">{tag}</span>' if tag else "")
            + "</div>")

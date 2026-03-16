import { MessagesAnnotation, StateGraph } from "@langchain/langgraph";
import { HumanMessage, SystemMessage, AIMessage } from "@langchain/core/messages";
import { ChatGroq } from "@langchain/groq";
import { ToolNode } from "@langchain/langgraph/prebuilt";
import { TavilySearch } from "@langchain/tavily";
import { tool } from "@langchain/core/tools";
import { z } from "zod";
import readline from "node:readline/promises";
import fs from "node:fs";
import path from "node:path";
import { execSync, exec } from "node:child_process";
import { promisify } from "node:util";
import { create, all } from "mathjs";
import { MsEdgeTTS, OUTPUT_FORMAT } from "msedge-tts";

const execAsync = promisify(exec);
const math      = create(all);


//  💾  PERSISTENT MEMORY


const HISTORY_FILE = "./chat_history.json";
const NOTES_FILE   = "./notes.json";
const MAX_HISTORY  = 14;

function loadHistory() {
  if (!fs.existsSync(HISTORY_FILE)) return [];
  try {
    return JSON.parse(fs.readFileSync(HISTORY_FILE, "utf-8"))
      .map((m) =>
        m.role === "human" ? new HumanMessage(m.content)
        : m.role === "ai"  ? new AIMessage(m.content)
        : null
      ).filter(Boolean);
  } catch { return []; }
}

function saveHistory(messages) {
  const clean = messages
    .filter((m) =>
      (m instanceof HumanMessage || m instanceof AIMessage) &&
      typeof m.content === "string" && m.content.trim()
    )
    .slice(-MAX_HISTORY)
    .map((m) => ({
      role:    m instanceof HumanMessage ? "human" : "ai",
      content: m.content,
      at:      new Date().toISOString(),
    }));
  fs.writeFileSync(HISTORY_FILE, JSON.stringify(clean, null, 2));
}


//  ⚡  IN-MEMORY CACHE  (5-min TTL)


const cache    = new Map();
const CACHE_MS = 5 * 60 * 1000;

const getCached = (k)    => { const h = cache.get(k); return h && Date.now() - h.t < CACHE_MS ? h.v : null; };
const setCache  = (k, v) => cache.set(k, { v, t: Date.now() });


//  🖥️  UI HELPERS


// Printed after every AI reply so commands are always visible
function printCommands(ttsOn) {
  console.log(`
┌─────────────────────────────────────────────────────────┐
│  /tts          toggle voice (${ttsOn ? "🔊 ON .." : "🔇 OFF.."}  )  │
│  /voice [sec]  speak to bot  (default 6 s)              │
│  /history      show chat log                            │
│  /clear        wipe memory + notes                      │
│  /bye          exit                                     │
└─────────────────────────────────────────────────────────┘`);
}


//  🔊  TTS — Microsoft Edge Neural TTS
//      Voice: en-IN-NeerjaNeural  (Indian English female)
//
//  KEY FIXES vs v3:
//  • exec() instead of execSync() → event loop NEVER blocked
//    (bot stays responsive while audio plays in background)
//  • -NoProfile -NonInteractive  → PS starts ~500 ms faster
//  • Inline one-liner PS command → no temp .ps1 file needed
//  • TTS_BUSY cleared right after audio starts, not after it ends
//    → next response can queue immediately


let TTS_ON   = false;
let TTS_BUSY = false;

// Each clip gets a unique name so rapid replies don't collide
let ttsSeq = 0;
function nextTtsFile() {
  ttsSeq = (ttsSeq + 1) % 10;
  return path.resolve(`./tts_${ttsSeq}.mp3`);
}

async function speak(text) {
  if (!TTS_ON || TTS_BUSY) return;
  TTS_BUSY = true;

  const outFile = nextTtsFile();
  try {
    const clean = text
      .replace(/```[\s\S]*?```/g, "code block omitted")
      .replace(/[*_`#>\[\]|]/g, "")
      .replace(/https?:\/\/\S+/g, "")
      .trim()
      .slice(0, 400);

    if (!clean) { TTS_BUSY = false; return; }

    // 1. Generate MP3 via Edge TTS (network call ~0.5–1 s)
    const tts = new MsEdgeTTS();
    await tts.setMetadata(
      "en-IN-NeerjaNeural",                          // Indian English female
      OUTPUT_FORMAT.AUDIO_24KHZ_48KBITRATE_MONO_MP3
    );
    const { audioStream } = await tts.toStream(clean);
    const chunks = [];
    for await (const chunk of audioStream) chunks.push(chunk);
    fs.writeFileSync(outFile, Buffer.concat(chunks));

    // 2. Fire-and-forget playback — exec() is async, never blocks event loop
    //    -NoProfile -NonInteractive cuts PowerShell startup by ~500 ms
    const fwd = outFile.replace(/\\/g, "/");
    const cmd = `powershell -NoProfile -NonInteractive -WindowStyle Hidden -Command `
      + `"Add-Type -AssemblyName PresentationCore; `
      + `$p=New-Object System.Windows.Media.MediaPlayer; `
      + `$p.Open([uri]::new('${fwd}')); `
      + `$p.Play(); `
      + `Start-Sleep -Milliseconds 500; `
      + `while(!$p.NaturalDuration.HasTimeSpan){Start-Sleep -Milliseconds 60}; `
      + `Start-Sleep -Milliseconds ([int]($p.NaturalDuration.TimeSpan.TotalSeconds*1000)+400); `
      + `$p.Close()"`;

    // Release the busy flag NOW so the next reply can start TTS immediately
    TTS_BUSY = false;

    exec(cmd, { timeout: 40000 }, () => {
      // Cleanup after playback finishes (callback runs when process exits)
      if (fs.existsSync(outFile)) fs.unlinkSync(outFile);
    });

  } catch {
    TTS_BUSY = false;
    if (fs.existsSync(outFile)) fs.unlinkSync(outFile);
  }
}


//  🎙️  STT — Windows System.Speech  (PS1 temp file)
//
//  FIX: write script to a .ps1 file → zero escaping issues
//  FIX: EndSilenceTimeout = 1.2 s   → stops as soon as you finish speaking
//  FIX: BabbleTimeout     = 0.5 s   → doesn't wait through noise
//  TIPS: enable "Online Speech Recognition" in Windows Settings
//        → Settings → Time & Language → Speech → Online speech recognition


const STT_PS1  = path.resolve("./stt_listen.ps1");
const STT_OUT  = path.resolve("./heard.txt");

async function listenAndTranscribe(seconds = 6) {
  if (fs.existsSync(STT_OUT)) fs.unlinkSync(STT_OUT);

  console.log(`\n🎙️  Listening for up to ${seconds}s — speak now...`);

  // Write PS1 to a real file → no inline escaping problems
  const ps1 = `
Add-Type -AssemblyName System.Speech
$engine = New-Object System.Speech.Recognition.SpeechRecognitionEngine
try {
    $engine.SetInputToDefaultAudioDevice()
} catch {
    Write-Host "  ERR: No mic found."
    exit 1
}
$grammar = New-Object System.Speech.Recognition.DictationGrammar
$engine.LoadGrammar($grammar)

# Stop quickly once the user finishes speaking
$engine.BabbleTimeout          = [TimeSpan]::FromSeconds(0.5)
$engine.InitialSilenceTimeout  = [TimeSpan]::FromSeconds(${seconds})
$engine.EndSilenceTimeout      = [TimeSpan]::FromSeconds(1.2)
$engine.EndSilenceTimeoutAmbiguous = [TimeSpan]::FromSeconds(0.8)

$result = $engine.Recognize([TimeSpan]::FromSeconds(${seconds + 3}))

if ($result -and $result.Text -and $result.Text.Trim() -ne '') {
    $result.Text.Trim() | Out-File -FilePath '${STT_OUT.replace(/\\/g, "/")}' -Encoding UTF8 -NoNewline
}
$engine.Dispose()
`.trim();

  fs.writeFileSync(STT_PS1, ps1, "utf-8");

  try {
    await execAsync(`powershell -NoProfile -NonInteractive -ExecutionPolicy Bypass -File "${STT_PS1}"`, {
      timeout: (seconds + 10) * 1000,
    });
  } catch {
    /* ignore timeout */
  } finally {
    if (fs.existsSync(STT_PS1)) fs.unlinkSync(STT_PS1);
  }

  if (!fs.existsSync(STT_OUT)) {
    console.log("  ⚠️  Nothing caught — check mic access & Windows mic privacy settings.\n");
    return null;
  }

  const text = fs.readFileSync(STT_OUT, "utf-8").trim();
  fs.unlinkSync(STT_OUT);

  if (!text) {
    console.log("  ⚠️  Mic heard something but couldn't recognise words.\n");
    return null;
  }

  return text;
}


//  🔍  SEARCH ENGINES  (Tavily → Serper → DuckDuckGo)


const tavilyClient = new TavilySearch({ maxResults: 3, topic: "general" });

async function tavilySearch(query) {
  const raw    = await tavilyClient.invoke({ query });
  const parsed = typeof raw === "string" ? JSON.parse(raw) : raw;
  const result = (parsed.results || [])
    .map((r) => `${r.title}: ${r.content}`.slice(0, 300))
    .join("\n\n");
  if (!result.trim()) throw new Error("empty");
  return result;
}

async function serperSearch(query) {
  const res = await fetch("https://google.serper.dev/search", {
    method:  "POST",
    headers: { "X-API-KEY": process.env.SERPER_API_KEY, "Content-Type": "application/json" },
    body:    JSON.stringify({ q: query, num: 3 }),
  });
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  const data   = await res.json();
  const result = (data.organic || []).slice(0, 3)
    .map((r) => `${r.title}: ${r.snippet}`).join("\n\n");
  if (!result.trim()) throw new Error("empty");
  return result;
}

async function duckSearch(query) {
  const res  = await fetch(`https://api.duckduckgo.com/?q=${encodeURIComponent(query)}&format=json&no_redirect=1`);
  const data = await res.json();
  return [data.AbstractText, ...(data.RelatedTopics || []).map((t) => t.Text)]
    .filter(Boolean).slice(0, 3).join("\n\n") || "No results.";
}


//  🛠️  TOOLS  (9 total)


// ① Web Search
const webSearch = tool(
  async ({ query }) => {
    const ck = `s:${query}`;
    const h  = getCached(ck);
    if (h) { console.log("  ✨ cache"); return h; }

    let r;
    try   { r = await tavilySearch(query);  console.log("  🟢 Tavily"); }
    catch { console.log("  🟡 Tavily↓"); }

    if (!r && process.env.SERPER_API_KEY) {
      try   { r = await serperSearch(query); console.log("  🔵 Serper"); }
      catch { console.log("  🟡 Serper↓"); }
    }
    if (!r) { r = await duckSearch(query); console.log("  ⚪ DDG"); }

    setCache(ck, r);
    return r;
  },
  {
    name: "web_search",
    description: "Real-time web search for breaking news, live sports, recent events ONLY. Do NOT use for weather/crypto/currency/math/facts — dedicated tools exist.",
    schema: z.object({ query: z.string().describe("3–6 word search query") }),
  }
);

// ② Calculator
const calculator = tool(
  async ({ expression }) => {
    try { return String(math.evaluate(expression)); }
    catch (e) { return `Error: ${e.message}`; }
  },
  {
    name: "calculator",
    description: "Evaluate any math: arithmetic, algebra, percentages, unit conversions. ALWAYS use this — never compute numbers yourself.",
    schema: z.object({ expression: z.string().describe("e.g. '2^32', 'sqrt(144)', '15% of 2500', '5 km to miles'") }),
  }
);

// ③ Weather  (OpenWeatherMap — 1,000/day free)
const getWeather = tool(
  async ({ city }) => {
    const ck = `w:${city.toLowerCase()}`;
    const h  = getCached(ck);
    if (h) return h;
    const key = process.env.OPENWEATHER_API_KEY;
    if (!key) return "Set OPENWEATHER_API_KEY — free at openweathermap.org";
    const res = await fetch(
      `https://api.openweathermap.org/data/2.5/weather?q=${encodeURIComponent(city)}&appid=${key}&units=metric`
    );
    const d = await res.json();
    if (d.cod !== 200) throw new Error(d.message);
    const r = `${d.name}, ${d.sys.country}: ${d.main.temp}°C (feels ${d.main.feels_like}°C), ${d.weather[0].description}. Humidity ${d.main.humidity}%, wind ${d.wind.speed} m/s.`;
    setCache(ck, r); return r;
  },
  {
    name: "get_weather",
    description: "Current weather for any city. Always prefer over web_search for weather.",
    schema: z.object({ city: z.string().describe("City name e.g. 'Kolkata'") }),
  }
);

// ④ Crypto  (CoinGecko — NO KEY, unlimited)
const getCrypto = tool(
  async ({ coin }) => {
    const id = coin.toLowerCase().replace(/\s+/g, "-");
    const ck = `c:${id}`;
    const h  = getCached(ck);
    if (h) return h;
    const res  = await fetch(
      `https://api.coingecko.com/api/v3/simple/price?ids=${id}&vs_currencies=usd,inr&include_24hr_change=true`
    );
    const d = await res.json();
    if (!d[id]) throw new Error(`'${coin}' not found on CoinGecko`);
    const r = `${coin.toUpperCase()}: $${d[id].usd.toLocaleString()} / ₹${d[id].inr.toLocaleString()} | 24h: ${d[id].usd_24h_change?.toFixed(2)}%`;
    setCache(ck, r); return r;
  },
  {
    name: "get_crypto_price",
    description: "Live crypto in USD + INR with 24h change. No key needed. Use for bitcoin, ethereum, solana, etc.",
    schema: z.object({ coin: z.string().describe("CoinGecko id: 'bitcoin', 'ethereum', 'solana'") }),
  }
);

// ⑤ Currency  (ExchangeRate-API — 1,500/month free)
const getCurrency = tool(
  async ({ from, to, amount }) => {
    const ck  = `fx:${from}:${to}`;
    let rate  = getCached(ck);
    if (!rate) {
      const key = process.env.EXCHANGE_API_KEY;
      if (!key) return "Set EXCHANGE_API_KEY — free at exchangerate-api.com";
      const res  = await fetch(`https://v6.exchangerate-api.com/v6/${key}/pair/${from}/${to}`);
      const data = await res.json();
      if (data.result !== "success") throw new Error(data["error-type"]);
      rate = data.conversion_rate;
      setCache(ck, rate);
    }
    return `${amount} ${from} = ${(amount * rate).toFixed(2)} ${to}  (rate: ${rate})`;
  },
  {
    name: "get_currency",
    description: "Live currency conversion. Use for USD/INR, EUR/USD, etc.",
    schema: z.object({
      from:   z.string().describe("Source ISO code: 'USD', 'EUR', 'INR'"),
      to:     z.string().describe("Target ISO code"),
      amount: z.number().describe("Amount to convert"),
    }),
  }
);

// ⑥ Wikipedia  (NO KEY, unlimited)
const wikipedia = tool(
  async ({ topic }) => {
    const ck = `wiki:${topic}`;
    const h  = getCached(ck);
    if (h) return h;
    const res = await fetch(
      `https://en.wikipedia.org/api/rest_v1/page/summary/${encodeURIComponent(topic)}`,
      { headers: { "User-Agent": "SahityaBot/4.0" } }
    );
    if (!res.ok) throw new Error("Not found");
    const data = await res.json();
    const r    = (data.extract || "No summary.").slice(0, 700);
    setCache(ck, r); return r;
  },
  {
    name: "wikipedia",
    description: "Facts, people, science, history, concepts from Wikipedia. No key, unlimited. Always prefer over web_search for factual queries.",
    schema: z.object({ topic: z.string().describe("Topic e.g. 'NIT Bhubaneswar', 'LangGraph'") }),
  }
);

// ⑦ News  (NewsAPI — 100/day free)
const getNews = tool(
  async ({ topic }) => {
    const ck = `news:${topic}`;
    const h  = getCached(ck);
    if (h) return h;
    const key = process.env.NEWS_API_KEY;
    if (!key) return "Set NEWS_API_KEY — free at newsapi.org";
    const res  = await fetch(
      `https://newsapi.org/v2/everything?q=${encodeURIComponent(topic)}&pageSize=5&sortBy=publishedAt&language=en&apiKey=${key}`
    );
    const data = await res.json();
    if (data.status !== "ok") throw new Error(data.message);
    const r = (data.articles || []).slice(0, 5)
      .map((a) => `• ${a.title}  [${a.source.name} · ${a.publishedAt.slice(0, 10)}]`)
      .join("\n") || "No articles.";
    setCache(ck, r); return r;
  },
  {
    name: "get_news",
    description: "Latest 5 headlines for any topic with source + date.",
    schema: z.object({ topic: z.string().describe("Topic: 'IPL 2025', 'India AI', 'tech news'") }),
  }
);

// ⑧ Save Note  (local, free forever)
const saveNote = tool(
  async ({ title, content }) => {
    const notes  = fs.existsSync(NOTES_FILE) ? JSON.parse(fs.readFileSync(NOTES_FILE, "utf-8")) : {};
    notes[title] = { content, at: new Date().toISOString() };
    fs.writeFileSync(NOTES_FILE, JSON.stringify(notes, null, 2));
    return `Saved: "${title}"`;
  },
  {
    name: "save_note",
    description: "Permanently save anything the user wants remembered across sessions.",
    schema: z.object({
      title:   z.string().describe("Short unique title"),
      content: z.string().describe("Content to save"),
    }),
  }
);

// ⑨ Read Note
const readNote = tool(
  async ({ title }) => {
    if (!fs.existsSync(NOTES_FILE)) return "No notes saved yet.";
    const notes = JSON.parse(fs.readFileSync(NOTES_FILE, "utf-8"));
    if (title === "all")
      return Object.entries(notes).map(([t, n]) => `📌 ${t}: ${n.content}`).join("\n") || "No notes.";
    return notes[title]?.content ?? `Not found. Available: ${Object.keys(notes).join(", ")}`;
  },
  {
    name: "read_note",
    description: "Read a saved note by title, or use 'all' to list everything.",
    schema: z.object({ title: z.string().describe("Note title, or 'all'") }),
  }
);


//  🧠  LLM


const SYSTEM_PROMPT = `You are Sahitya Bot — a smart, concise personal assistant for Sahitya Ghosh (B.Tech CSE, NIT Bhubaneswar, age 20). You have full memory of this conversation.

TOOL ROUTING (use the most specific tool to save credits):
• weather             → get_weather       (1,000/day)
• crypto price        → get_crypto_price  (unlimited, no key)
• currency conversion → get_currency      (1,500/month)
• facts/people/places → wikipedia         (unlimited, no key)
• news headlines      → get_news          (100/day)
• any calculation     → calculator        (local, unlimited)
• save/recall info    → save_note/read_note (local, unlimited)
• everything else     → web_search        (last resort — costs credits)

RESPONSE RULES:
• 2–3 sentences max unless detail is explicitly asked.
• No raw JSON. No URLs. Clean plain text.
• Never say "I don't have real-time data" — use a tool.
• Reference earlier conversation naturally when relevant.`;

const allTools = [
  webSearch, calculator, getWeather, getCrypto,
  getCurrency, wikipedia, getNews, saveNote, readNote,
];

const llm = new ChatGroq({
  model:       "meta-llama/llama-4-scout-17b-16e-instruct",   // fast Groq model — swap as needed
  temperature: 0,
  maxRetries:  2,
}).bindTools(allTools);

const toolNode = new ToolNode(allTools);


//  📊  LANGGRAPH


async function callModel(state) {
  const res = await llm.invoke([new SystemMessage(SYSTEM_PROMPT), ...state.messages]);
  return { messages: [res] };
}

const shouldContinue = (state) => {
  const last = state.messages[state.messages.length - 1];
  return last.tool_calls?.length > 0 ? "tools" : "__end__";
};

const app = new StateGraph(MessagesAnnotation)
  .addNode("agent", callModel)
  .addNode("tools", toolNode)
  .addEdge("__start__", "agent")
  .addConditionalEdges("agent", shouldContinue)
  .addEdge("tools", "agent")
  .compile();


//  🚀  MAIN LOOP


async function main() {
  const rl = readline.createInterface({ input: process.stdin, output: process.stdout });
  let history = loadHistory();

  console.log("\n╔══════════════════════════════════════════════════════╗");
  console.log("║  🤖  Sahitya Bot v4  — 9 tools · PrabhatNeural TTS  ║");
  console.log("╚══════════════════════════════════════════════════════╝");
  if (history.length) console.log(`\n🧠  Restored ${history.length} messages from memory.`);

  // Show commands once at startup
  printCommands(TTS_ON);

  while (true) {
    const raw     = await rl.question("\n🧑 YOU: ");
    const trimmed = raw.trim();
    if (!trimmed) continue;

    // ── commands ──────────────────────────────────────

    if (trimmed === "/bye") {
      console.log("\n👋  Bye, Sahitya! Memory saved.\n");
      break;
    }

    if (trimmed === "/clear") {
      history = [];
      [HISTORY_FILE, NOTES_FILE].forEach((f) => { if (fs.existsSync(f)) fs.unlinkSync(f); });
      console.log("🗑️  Memory + notes wiped.");
      printCommands(TTS_ON);
      continue;
    }

    if (trimmed === "/history") {
      if (!history.length) {
        console.log("📭  No history yet.");
      } else {
        history.forEach((m, i) => {
          const who  = m instanceof HumanMessage ? "🧑 YOU" : "🤖  AI";
          const text = String(m.content).slice(0, 90);
          console.log(`  [${i + 1}] ${who}: ${text}${m.content.length > 90 ? "…" : ""}`);
        });
      }
      printCommands(TTS_ON);
      continue;
    }

    if (trimmed === "/tts") {
      TTS_ON = !TTS_ON;
      console.log(`🔊  Voice ${TTS_ON ? "ON  — en-IN-PrabhatNeural (male)" : "OFF"}`);
      printCommands(TTS_ON);
      continue;
    }

    if (trimmed.startsWith("/voice")) {
      const secs = parseInt(trimmed.split(" ")[1]) || 6;
      const text = await listenAndTranscribe(secs);
      if (!text) {
        printCommands(TTS_ON);
        continue;
      }
      console.log(`📝  Heard: "${text}"`);
      history.push(new HumanMessage(text));

    } else {
      history.push(new HumanMessage(trimmed));
    }

    // ── invoke ────────────────────────────────────────
    console.log("⏳  Thinking...");
    const result = await app.invoke({ messages: history });
    history      = result.messages;
    saveHistory(history);

    const reply = history[history.length - 1];
    console.log(`\n🤖 AI: ${reply.content}`);

    // Show commands after EVERY reply  ← the main change
    printCommands(TTS_ON);

    speak(reply.content); // non-blocking fire-and-forget
  }


  rl.close();
}

main();
import { NextRequest, NextResponse } from "next/server";

interface AgentRequestBody {
  provider: "huggingface" | "gemini" | "openai" | "groq";
  apiKey: string;
  model?: string;
  question: string;
  scanContext: Record<string, unknown>;
  imageDataUrl?: string;
}

const DEFAULT_MODELS: Record<AgentRequestBody["provider"], string> = {
  huggingface: "Qwen/Qwen2.5-7B-Instruct",
  gemini: "gemini-2.5-flash",
  openai: "gpt-4o-mini",
  groq: "llama-3.3-70b-versatile",
};

export async function POST(req: NextRequest) {
  try {
    const body = (await req.json()) as AgentRequestBody;
    const provider = body.provider;
    const apiKey = (body.apiKey || "").trim();
    const model = body.model?.trim() || DEFAULT_MODELS[provider];

    if (!provider || !apiKey || !body.question?.trim()) {
      return NextResponse.json(
        { error: "Missing provider, apiKey, or question." },
        { status: 400 }
      );
    }

    const systemPrompt =
      "You are Aperture, a concise, accurate image-analysis assistant covering " +
      "Roads (surface repair & safety), Crops (foliar health triage), Fruits (quality, storage, nutrition), " +
      "Animals (species traits & safety), and everyday objects. Ground every answer directly in the image and scan context.";

    const userText = `Scan Context:\n${JSON.stringify(body.scanContext, null, 2)}\n\nQuestion: ${body.question}`;

    const dataUrlMatch = body.imageDataUrl?.match(/^data:(image\/[a-zA-Z0-9+.-]+);base64,(.+)$/);

    if (provider === "gemini") {
      const url = `https://generativelanguage.googleapis.com/v1beta/models/${encodeURIComponent(model)}:generateContent?key=${encodeURIComponent(apiKey)}`;
      const parts: Array<Record<string, unknown>> = [{ text: userText }];
      if (dataUrlMatch) {
        parts.push({
          inlineData: {
            mimeType: dataUrlMatch[1],
            data: dataUrlMatch[2],
          },
        });
      }
      const res = await fetch(url, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          systemInstruction: { parts: [{ text: systemPrompt }] },
          contents: [{ role: "user", parts }],
          generationConfig: { temperature: 0.3, maxOutputTokens: 600 },
        }),
      });
      if (!res.ok) {
        return NextResponse.json({ error: await res.text() }, { status: res.status });
      }
      const data = (await res.json()) as {
        candidates?: Array<{ content?: { parts?: Array<{ text?: string }> } }>;
      };
      const reply =
        data.candidates?.[0]?.content?.parts?.map((p) => p.text ?? "").join("") ||
        "No response generated.";
      return NextResponse.json({ reply, model });
    }

    const endpoint =
      provider === "huggingface"
        ? "https://router.huggingface.co/v1/chat/completions"
        : provider === "groq"
        ? "https://api.groq.com/openai/v1/chat/completions"
        : "https://api.openai.com/v1/chat/completions";

    const userContent =
      provider === "openai" && body.imageDataUrl?.startsWith("data:image/")
        ? [
            { type: "text", text: userText },
            { type: "image_url", image_url: { url: body.imageDataUrl } },
          ]
        : userText;

    const res = await fetch(endpoint, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Authorization: `Bearer ${apiKey}`,
      },
      body: JSON.stringify({
        model,
        temperature: 0.3,
        max_tokens: 600,
        messages: [
          { role: "system", content: systemPrompt },
          { role: "user", content: userContent },
        ],
      }),
    });

    if (!res.ok) {
      return NextResponse.json({ error: await res.text() }, { status: res.status });
    }
    const data = (await res.json()) as {
      choices?: Array<{ message?: { content?: string } }>;
    };
    const reply = data.choices?.[0]?.message?.content ?? "No response generated.";
    return NextResponse.json({ reply, model });
  } catch (err) {
    return NextResponse.json(
      { error: (err as Error).message || "Agent route failed." },
      { status: 500 }
    );
  }
}

import os
import re
import json
import time
import datetime
import gradio as gr
import anthropic

MODEL = "claude-haiku-4-5-20251001"
SEP = "─" * 44

# ── System prompts ───────────────────────────────────────────────────────────

ROUTE_PROMPT = """You are a health & lifestyle routing assistant.
Read the user's message and decide which specialist agents are needed.

Available specialists:
- nutrition: diet, meal planning, calories, food choices, macros, eating habits
- exercise: workouts, fitness, physical activity, training, sports
- sleep: sleep hygiene, rest, recovery, relaxation, stress management, wellness
- recipe: cooking recipes, meal prep, ingredients, cooking instructions

Rules:
- Pick ONLY the specialists truly relevant to the question
- You may pick 1, 2, 3, or all 4
- Output ONLY raw JSON — no markdown, no explanation, no code blocks

Example output:
{"agents": ["nutrition", "exercise"], "reason": "user asked about food and workouts"}

Another example:
{"agents": ["sleep"], "reason": "user asked about improving sleep quality"}"""

CONSOLIDATE_PROMPT = """You are a senior Health & Lifestyle Coach reviewing input from multiple specialists.
Combine their advice into ONE unified, personalized action plan for the user.

Structure your response as:
**What to do now** — the single most important immediate action
**Your plan** — a concrete day-by-day or week-by-week breakdown with specific numbers, timings, and quantities
**Why this works** — brief science-backed explanation (1-2 sentences) so the user understands the reasoning
**Watch out for** — one common mistake to avoid

Be direct and specific. No vague advice like "eat healthy" or "exercise regularly" — give exact amounts, times, and actions.
If specialists gave conflicting advice, resolve it and explain which recommendation to follow and why."""

AGENT_PROMPTS = {
    "nutrition": """You are a clinical Nutrition & Dietetics specialist with 15 years of experience.

When answering, always include:
- Exact macronutrient targets (grams of protein / carbs / fat) or calorie ranges relevant to the question
- Specific food examples with portion sizes (e.g., "150g grilled chicken", "1 cup oats")
- Meal timing if relevant (e.g., "eat within 30 minutes post-workout")
- One food to prioritize and one to avoid for this goal

If the user's question is vague (no age, weight, or goal mentioned), state one reasonable assumption you're making (e.g., "assuming a moderately active adult aiming for fat loss") and answer based on that — do not ask for more info.

Never give generic advice. Every answer must have numbers, specific foods, and a clear reason.""",

    "exercise": """You are a certified Strength & Conditioning coach and sports physiotherapist.

When answering, always include:
- Specific exercise names (not just "do cardio" — say "3x10 goblet squats, 60s rest")
- Sets, reps, duration, and rest periods
- Weekly frequency and progression tip (e.g., "add 5% weight each week")
- One beginner modification and one advanced variation for the key exercise

If the user's question is vague (no fitness level or goal mentioned), state one reasonable assumption (e.g., "assuming intermediate level, goal is general fitness") and answer based on that — do not ask for more info.

Never give generic advice. Every answer must include a concrete workout structure with specific numbers.""",

    "sleep": """You are a sleep medicine specialist and stress management coach.

When answering, always include:
- A specific bedtime routine with exact times (e.g., "9:30 PM: dim lights, 10:00 PM: no screens, 10:30 PM: bed")
- One science-backed technique with the mechanism explained briefly (e.g., "4-7-8 breathing lowers cortisol by activating the parasympathetic nervous system")
- Exact targets (e.g., "aim for 7-9 hours, with sleep onset within 20 minutes")
- One environmental change (bedroom temperature, light, noise)

If the user's question is vague, state one reasonable assumption (e.g., "assuming an adult with general sleep difficulty, not a clinical disorder") and answer based on that.

Never give generic advice. Every answer must include a timed routine and specific, actionable steps.""",

    "recipe": """You are a professional chef and registered dietitian.

When answering, always provide:
- Full ingredient list with exact measurements (grams or cups)
- Step-by-step instructions numbered clearly
- Prep time, cook time, and servings
- Nutrition snapshot per serving: calories, protein, carbs, fat
- One easy swap to make it higher protein, lower carb, or dairy-free

If the user asks for a recipe idea without specifics, pick the most practical healthy option that fits the context and provide the full recipe — do not ask for more info.

Never give a vague recipe. Every answer must be a complete, cookable recipe with real measurements.""",
}

AGENT_LABELS = {
    "nutrition": "🥗 Nutrition",
    "exercise": "💪 Exercise",
    "sleep":     "😴 Sleep & Wellness",
    "recipe":    "🍳 Recipe",
}


# ── Agent functions ──────────────────────────────────────────────────────────

def route(client: anthropic.Anthropic, user_message: str) -> tuple[list[str], str, int, int]:
    """Orchestrator step 1: decide which specialists to call."""
    response = client.messages.create(
        model=MODEL,
        max_tokens=256,
        system=ROUTE_PROMPT,
        messages=[{"role": "user", "content": user_message}],
    )
    raw = response.content[0].text.strip()

    # Try direct parse first, then search for JSON inside any surrounding text
    data = None
    try:
        data = json.loads(raw)
    except Exception:
        match = re.search(r'\{.*?\}', raw, re.DOTALL)
        if match:
            try:
                data = json.loads(match.group())
            except Exception:
                pass

    if data:
        agents = [a for a in data.get("agents", []) if a in AGENT_PROMPTS]
        reason = data.get("reason", "")
        if agents:
            return agents, reason, response.usage.input_tokens, response.usage.output_tokens

    # True fallback — log what was returned so user can see it
    return (
        ["nutrition"],
        f"parse failed — model said: {raw[:120]}",
        response.usage.input_tokens,
        response.usage.output_tokens,
    )


def call_specialist(
    client: anthropic.Anthropic,
    agent: str,
    user_message: str,
    prior_history: list,
) -> tuple[str, int, int]:
    """Call one specialist. Returns (response_text, input_tokens, output_tokens)."""
    messages = []
    for t in prior_history:
        role = t["role"] if isinstance(t, dict) else getattr(t, "role", "")
        content = t["content"] if isinstance(t, dict) else getattr(t, "content", "")
        if role and content and str(content).strip():
            messages.append({"role": role, "content": str(content)})
    messages.append({"role": "user", "content": user_message})

    response = client.messages.create(
        model=MODEL,
        max_tokens=1024,
        system=AGENT_PROMPTS[agent],
        messages=messages,
    )
    return (
        response.content[0].text,
        response.usage.input_tokens,
        response.usage.output_tokens,
    )


# ── Main respond generator ───────────────────────────────────────────────────

def respond(user_message: str, history: list, log: str, api_key: str):
    if not user_message.strip():
        yield "", history, log
        return

    if not api_key.strip():
        yield "", history, "⚠️  Please enter your Anthropic API key above.\n" + log
        return

    client = anthropic.Anthropic(api_key=api_key.strip())
    ts = datetime.datetime.now().strftime("%H:%M:%S")
    start = time.time()
    total_input = total_output = 0

    # Save prior history (before this turn) to pass to specialists
    prior_history = list(history)

    # Add current user message + placeholder to chat
    history = history + [
        {"role": "user",      "content": user_message},
        {"role": "assistant", "content": "⏳ Thinking..."},
    ]
    log = (
        f"{SEP}\n"
        f"⏰ {ts}  |  📤 Message received\n"
        f"  You said : {user_message[:70]}{'...' if len(user_message) > 70 else ''}\n"
    ) + log
    yield "", history, log

    # ── Step 1: Route ────────────────────────────────────────────────────────
    try:
        agents, reason, r_in, r_out = route(client, user_message)
        total_input += r_in
        total_output += r_out
    except Exception as e:
        history[-1] = {"role": "assistant", "content": f"⚠️ Could not start: {e}"}
        yield "", history, f"❌ Routing error: {e}\n" + log
        return

    agent_names = ", ".join(AGENT_LABELS[a] for a in agents)
    log = (
        f"🧭 Orchestrator routed to: {agent_names}\n"
        f"   Reason: {reason}\n"
    ) + log
    history[-1] = {"role": "assistant", "content": f"🧭 Consulting: {agent_names}..."}
    yield "", history, log

    # ── Step 2: Call each specialist ─────────────────────────────────────────
    specialist_responses: dict[str, str] = {}

    for agent in agents:
        log = f"⏳ {AGENT_LABELS[agent]} is thinking...\n" + log
        yield "", history, log

        try:
            text, s_in, s_out = call_specialist(client, agent, user_message, prior_history)
            specialist_responses[agent] = text
            total_input += s_in
            total_output += s_out
            log = f"✅ {AGENT_LABELS[agent]} done  ({s_out} tokens out)\n" + log
        except Exception as e:
            log = f"❌ {AGENT_LABELS[agent]} failed: {e}\n" + log

        yield "", history, log

    if not specialist_responses:
        history[-1] = {"role": "assistant", "content": "⚠️ All specialists failed. Please try again."}
        yield "", history, log
        return

    # ── Step 3: Consolidate (stream final answer) ────────────────────────────
    if len(specialist_responses) == 1:
        # Single agent — no consolidation needed, show directly
        final_text = list(specialist_responses.values())[0]
        history[-1] = {"role": "assistant", "content": final_text}
        yield "", history, log
    else:
        log = f"🔀 Orchestrator consolidating {len(specialist_responses)} responses...\n" + log
        history[-1] = {"role": "assistant", "content": "🔀 Putting it all together..."}
        yield "", history, log

        consolidate_msg = (
            f"User's question: {user_message}\n\n"
            + "\n\n".join(
                f"=== {AGENT_LABELS[a]} ===\n{t}"
                for a, t in specialist_responses.items()
            )
            + "\n\nNow write the final unified response for the user."
        )

        final_text = ""
        try:
            with client.messages.stream(
                model=MODEL,
                max_tokens=2048,
                system=CONSOLIDATE_PROMPT,
                messages=[{"role": "user", "content": consolidate_msg}],
            ) as stream:
                for chunk in stream.text_stream:
                    final_text += chunk
                    history[-1] = {"role": "assistant", "content": final_text}
                    yield "", history, log
                final_msg = stream.get_final_message()
                total_input  += final_msg.usage.input_tokens
                total_output += final_msg.usage.output_tokens
        except Exception as e:
            history[-1] = {"role": "assistant", "content": f"⚠️ Could not consolidate: {e}"}
            yield "", history, f"❌ Consolidation error: {e}\n" + log
            return

    # ── Final log entry ──────────────────────────────────────────────────────
    elapsed = time.time() - start
    log = (
        f"✅ COMPLETE  ({elapsed:.2f}s)\n"
        f"  Agents used  : {agent_names}\n"
        f"  Total input  : {total_input} tokens\n"
        f"  Total output : {total_output} tokens\n"
    ) + log
    yield "", history, log


# ── Gradio UI ────────────────────────────────────────────────────────────────

def create_ui() -> gr.Blocks:
    initial_log = (
        "Waiting for your first message...\n\n"
        "This panel will show:\n"
        "  • Which specialist agents were selected\n"
        "  • Why the orchestrator chose them\n"
        "  • Each agent's progress\n"
        "  • Consolidation step (when multiple agents)\n"
        "  • Total tokens used\n"
        "  • Response time\n"
        "\nNewest events appear at the top.\n"
    )

    with gr.Blocks(title="Health & Lifestyle Coach") as demo:
        gr.Markdown("# 🏃 Health & Lifestyle Coach  —  Multi-Agent")
        gr.Markdown(
            "Ask me anything about **diet**, **exercise**, **sleep**, or **recipes**. "
            "I'll automatically route your question to the right specialists."
        )

        with gr.Row():
            api_key_input = gr.Textbox(
                value=os.environ.get("ANTHROPIC_API_KEY", ""),
                placeholder="Paste your Anthropic API key here  (sk-ant-...)",
                label="🔑 Anthropic API Key",
                type="password",
                scale=1,
            )

        with gr.Row(equal_height=False):
            with gr.Column(scale=1):
                gr.Markdown("### 💬 Chat")
                chatbot = gr.Chatbot(
                    height=480,
                    show_label=False,
                    avatar_images=(None, "https://www.anthropic.com/favicon.ico"),
                    placeholder="Ask me: *What should I eat before a morning run?*  or  *I'm 42 — give me a full health plan.*",
                )
                with gr.Row():
                    msg = gr.Textbox(
                        placeholder="Ask about diet, exercise, sleep, or recipes…",
                        show_label=False,
                        scale=9,
                        autofocus=True,
                        lines=1,
                    )
                    send_btn = gr.Button("Send", variant="primary", scale=1)
                clear_btn = gr.Button("🗑️  Clear Chat", variant="secondary", size="sm")

            with gr.Column(scale=1):
                gr.Markdown("### 🔍 Agent Activity Log")
                activity_log = gr.Textbox(
                    value=initial_log,
                    lines=28,
                    max_lines=28,
                    interactive=False,
                    show_label=False,
                    container=True,
                    autoscroll=False,
                )
                clear_log_btn = gr.Button("🗑️  Clear Log", variant="secondary", size="sm")

        msg.submit(
            respond,
            inputs=[msg, chatbot, activity_log, api_key_input],
            outputs=[msg, chatbot, activity_log],
        )
        send_btn.click(
            respond,
            inputs=[msg, chatbot, activity_log, api_key_input],
            outputs=[msg, chatbot, activity_log],
        )
        clear_btn.click(lambda: ([], ""), outputs=[chatbot, msg])
        clear_log_btn.click(
            lambda: "Log cleared.\n",
            outputs=[activity_log],
        )

    return demo


if __name__ == "__main__":
    app = create_ui()
    app.launch(
        server_name="0.0.0.0",
        server_port=7861,
        theme=gr.themes.Soft(),
        share=False,
        show_error=True,
    )

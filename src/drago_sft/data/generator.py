"""RFC-0005 task 5: programmatic random-schema generator. Gold calls are exact by construction; everything is a function of (seed, index).

Behaviours: call, error, sequential, multi_turn, no_call, no_fit, clarify (half of the clarify items get a follow-up turn and a call).
Requests are openers x endings (192 frames per behaviour), replies are openers x bodies x closers (at least 60 per behaviour)."""
from __future__ import annotations

import random

from .common import MAX_BLOCK_TOKENS, approx_tokens, dumps, make_record, stable_hash

# (verb, third person)
VERBS = [("get", "Gets"), ("find", "Finds"), ("search", "Searches for"), ("book", "Books"), ("cancel", "Cancels"), ("create", "Creates"), ("update", "Updates"),
         ("delete", "Deletes"), ("check", "Checks"), ("send", "Sends"), ("schedule", "Schedules"), ("renew", "Renews"), ("order", "Orders"), ("track", "Tracks"),
         ("register", "Registers"), ("list", "Lists"), ("reserve", "Reserves"), ("pay", "Pays"), ("share", "Shares"), ("request", "Requests"), ("record", "Records"),
         ("confirm", "Confirms"), ("approve", "Approves"), ("archive", "Archives")]
NOUNS = ["booking", "order", "report", "appointment", "ticket", "invoice", "reminder", "delivery", "record", "payment", "membership", "request", "account",
         "schedule", "message", "permit", "listing", "quote", "receipt", "enrolment", "claim", "voucher", "profile", "alert", "summary", "pass", "plan"]
DOMAINS = ["hotel", "clinic", "farm", "school", "market", "transport", "library", "gym", "salon", "bank", "water", "power", "church", "restaurant", "pharmacy",
           "cinema", "courier", "rental", "insurance", "museum", "airline", "bus", "ferry", "hostel", "bakery", "garage", "laundry", "nursery", "stadium", "clinic_lab",
           "cocoa", "fishing", "tailor", "printing", "catering", "parking", "hospital", "college", "radio", "event"]

NAMES = ["Ama Mensah", "Kofi Boateng", "Abena Owusu", "Kwame Asante", "Akosua Darko", "Yaw Ofori", "Efua Quaye", "Kojo Annan", "Adwoa Sarpong", "Kwesi Appiah",
         "Esi Arthur", "Nana Addo", "Grace Okafor", "Daniel Smith", "Fatima Bello", "John Tetteh", "Mary Amoah", "Samuel Kyei", "Linda Frimpong", "Peter Nkansah"]
CITIES = ["Accra", "Kumasi", "Tamale", "Takoradi", "Cape Coast", "Sunyani", "Ho", "Koforidua", "Tema", "Obuasi", "Techiman", "Bolgatanga", "Wa", "Winneba",
          "Lagos", "Nairobi", "Abidjan", "London", "Lome", "Kigali"]
FREE_TEXTS = ["please call me back", "bring the signed documents", "we will arrive late", "the gate is now open", "keep two seats for us", "the meeting has been moved",
              "deliver it to the front desk", "my child is not feeling well", "the payment has been made", "send the latest price list", "remember to lock the door",
              "I need a quiet room", "the goods arrived damaged", "please use the side entrance", "we are running out of water", "thank you for your patience",
              "the car will not start", "reserve a table by the window", "I will pay on arrival", "the class starts earlier now"]
ITEMS = ["rice", "maize flour", "cement", "school uniforms", "solar lamps", "plantain", "cooking oil", "exercise books", "mosquito nets", "fertiliser", "bread", "charcoal",
         "tomatoes", "water tanks", "phone chargers", "sandals", "cloth", "smoked fish", "seedlings", "paint"]


def _date(r):
    return f"2027-{r.randint(1, 12):02d}-{r.randint(1, 28):02d}"


def _time(r):
    return f"{r.randint(6, 21):02d}:{r.choice(['00', '15', '30', '45'])}"


def _code(r):
    return "".join(r.choice("ABCDEFGHJKLMNPRSTUVWXYZ") for _ in range(2)) + "-" + str(r.randint(1000, 9999))


# name: (type, extra schema, description, [request phrases], sampler, label)
PROPS = {
    "city": ("string", {}, "Name of the city", ["in {v}", "for the city of {v}", "over in {v}"], lambda r: r.choice(CITIES), "city"),
    "destination": ("string", {}, "Place to go to", ["going to {v}", "with {v} as the destination", "bound for {v}"], lambda r: r.choice(CITIES), "destination"),
    "customer_name": ("string", {}, "Full name of the customer", ["for {v}", "under the name {v}", "for the customer {v}"], lambda r: r.choice(NAMES), "customer name"),
    "recipient": ("string", {}, "Who should receive it", ["to be received by {v}", "addressed to {v}", "with {v} as the recipient"], lambda r: r.choice(NAMES), "recipient"),
    "email": ("string", {}, "Email address", ["using the email {v}", "with email address {v}", "and the email is {v}"], lambda r: r.choice(NAMES).split()[0].lower() + str(r.randint(1, 99)) + "@example.com", "email address"),
    "reference_code": ("string", {}, "Reference code of the item", ["with reference {v}", "under code {v}", "where the reference code is {v}"], _code, "reference code"),
    "item": ("string", {}, "Product or item name", ["for {v}", "concerning the {v}", "where the item is {v}"], lambda r: r.choice(ITEMS), "item"),
    "note": ("string", {}, "Free text note to attach", ['with the note "{v}"', 'and add the note "{v}"', 'with a note saying "{v}"'], lambda r: r.choice(FREE_TEXTS), "note"),
    "date": ("string", {"format": "date"}, "Date in ISO 8601 form", ["on {v}", "dated {v}", "for the date {v}"], _date, "date"),
    "due_date": ("string", {"format": "date"}, "Due date in ISO 8601 form", ["due on {v}", "with a due date of {v}", "that falls due on {v}"], _date, "due date"),
    "time": ("string", {"format": "time"}, "Time of day, 24 hour clock", ["at {v}", "for {v} on the clock", "with the time set to {v}"], _time, "time"),
    "quantity": ("integer", {}, "Number of units", ["with a quantity of {v}", "for {v} units", "where the quantity is {v}"], lambda r: r.randint(2, 40), "quantity"),
    "guests": ("integer", {}, "Number of people", ["for {v} people", "with {v} guests", "where {v} people are coming"], lambda r: r.randint(2, 30), "number of people"),
    "max_results": ("integer", {}, "Maximum number of results to return", ["showing at most {v} results", "with no more than {v} results", "limited to {v} results"], lambda r: r.randint(3, 25), "maximum number of results"),
    "amount": ("number", {}, "Amount of money in Ghana cedis", ["for an amount of {v} cedis", "worth {v} cedis", "where the amount is {v} cedis"], lambda r: r.choice([r.randint(10, 900), r.randint(10, 900) + 0.5]), "amount"),
    "weight_kg": ("number", {}, "Weight in kilograms", ["weighing {v} kg", "with a weight of {v} kg", "where the weight is {v} kg"], lambda r: r.choice([r.randint(1, 80), r.randint(1, 80) + 0.5]), "weight in kilograms"),
    "priority": ("string", {"enum": ["low", "medium", "high"]}, "Priority level", ["with {v} priority", "marked as {v} priority", "and set the priority to {v}"], None, "priority level"),
    "payment_method": ("string", {"enum": ["cash", "card", "mobile_money"]}, "How to pay", ["paying by {v}", "using {v} as the payment method", "with payment by {v}"], None, "payment method"),
    "language": ("string", {"enum": ["english", "twi", "french"]}, "Preferred language", ["in the {v} language", "with {v} as the language", "and use {v}"], None, "language"),
    "category": ("string", {"enum": ["standard", "express", "premium"]}, "Service category", ["as {v} service", "in the {v} category", "choosing the {v} option"], None, "category"),
    "notify": ("boolean", {}, "Whether to send a notification", None, None, "notification"),
    "insured": ("boolean", {}, "Whether to add insurance", None, None, "insurance"),
    "tags": ("array", {"items": {"type": "string"}}, "Labels to attach", ["tagged {v}", "with the tags {v}", "labelled {v}"], lambda r: r.sample(["urgent", "family", "work", "weekly", "personal", "office"], 2), "tags"),
    "seat_numbers": ("array", {"items": {"type": "integer"}}, "Seat numbers", ["for seats {v}", "with seat numbers {v}", "choosing seats {v}"], lambda r: sorted(r.sample(range(1, 60), 2)), "seat numbers"),
}
BOOL_PHRASES = {"notify": ("with a notification turned on", "with no notification"), "insured": ("with insurance added", "without insurance")}

OPENERS = [("", "."), ("Please ", "."), ("Kindly ", "."), ("Can you ", "?"), ("Could you ", "?"), ("Would you ", "?"), ("I need you to ", "."), ("I want you to ", "."),
           ("I would like you to ", "."), ("Help me ", "."), ("Hey, ", "."), ("Hello, please ", "."), ("Hi, can you ", "?"), ("Quickly, ", "."), ("Go ahead and ", "."),
           ("I'd like to ", ".")]
ENDINGS = ["", " for me", " please", " if you can", " as soon as possible", ", thank you", ", thanks", " when you get a chance", " right away", ", it matters to me",
           ", I am in a hurry", " and let me know"]

CALL_OPEN = ["", "Done. ", "All set. ", "Sorted. ", "Good news. ", "Here you go. "]
CALL_BODY = ["The {noun} request is {status}; the reference is {ref}.", "Your {noun} is {status}. Reference: {ref}.", "I have handled the {noun}: status {status}, reference {ref}.",
             "The system reports the {noun} as {status} under reference {ref}."]
CLOSERS = ["", " Anything else?", " Let me know if you need more.", " Keep the reference safe."]
ERR_OPEN = ["Sorry, ", "Unfortunately, ", "I'm afraid ", "Apologies, ", "That did not work: "]
ERR_BODY = ["the {noun} request failed with this error: {err}.", "the tool returned an error: {err}.", "I could not complete the {noun} because: {err}.", "the system said: {err}."]
ERRORS = ["the service is temporarily unavailable", "no matching record was found", "permission was denied for this account", "the request timed out",
          "the chosen slot is already taken", "the account is not active", "the payment was declined", "the office is closed on that day"]
NOFIT_OPEN = ["Sorry, ", "Unfortunately, ", "I'm afraid ", "Apologies, ", "I wish I could, but ", ""]
NOFIT_BODY = ["none of the available tools can {act}.", "I don't have a tool that can {act}.", "I am not able to {act} with the tools listed here.",
              "there is no tool here to {act}."]
NOFIT_CLOSE = ["", " You may need another service for that.", " Is there something else I can do?"]
CLAR_OPEN = ["Sure. ", "Happy to help. ", "Of course. ", "No problem. ", "I can do that. ", ""]
CLAR_BODY = ["What {label} should I use?", "Which {label} would you like?", "Could you tell me the {label}?", "What is the {label}?"]
CLAR_CLOSE = ["", " I need it to continue.", " Then I will go ahead."]
FOLLOW = ["{p}.", "It is {v}.", "Use {v}.", "The {label} is {v}.", "Please use {v}."]
AGAIN = ["Now do the same {p}.", "Can you do that again, this time {p}?", "Great. Repeat it {p}.", "One more like that, but {p}.", "Also do it {p}, please."]

# knowledge-light requests that need no tool: (request body, reply bodies)
NO_CALL = [
    ("say hello to my friend {n}", ["Hello {n}! I hope your day is going well.", "Hi {n}, it is good to meet you.", "Greetings, {n}! Wishing you a lovely day."]),
    ("write a short birthday wish for {n}", ["Happy birthday, {n}! May your year be full of joy.", "Wishing you a wonderful birthday, {n}.", "Happy birthday to you, {n}. Enjoy your special day."]),
    ("write a short thank-you message to {n}", ["Dear {n}, thank you very much for your kindness.", "Thank you, {n}. I truly appreciate your help.", "{n}, I am grateful for all you have done."]),
    ("write a brief apology to {n} for being late", ["Dear {n}, I am sorry for being late. Thank you for waiting.", "{n}, please forgive me for arriving late.", "I apologise for the delay, {n}."]),
    ("congratulate {n} on a new job", ["Congratulations on your new job, {n}!", "Well done, {n}. I wish you success in your new role.", "Great news, {n}! All the best in the new job."]),
    ("write a kind note to encourage {n} before an exam", ["{n}, you have prepared well. Believe in yourself.", "Good luck, {n}. Take your time and do your best.", "You can do this, {n}. Stay calm and focused."]),
    ("help me wish {n} a safe journey", ["Safe journey, {n}. Travel well.", "Have a good trip, {n}, and arrive safely.", "Wishing you a smooth journey, {n}."]),
    ("write a get-well message for {n}", ["Get well soon, {n}. We are thinking of you.", "{n}, I hope you feel better very soon.", "Wishing you a quick recovery, {n}."]),
    ("tell {n} good night from me", ["Good night, {n}. Sleep well.", "Rest well, {n}. Good night.", "Sweet dreams, {n}."]),
    ("write a short invitation asking {n} to lunch", ["Dear {n}, would you like to join me for lunch?", "{n}, let's have lunch together. Are you free?", "Hi {n}, I would love to have you over for lunch."]),
    ("draft a polite reminder to {n} about our meeting", ["Hi {n}, just a friendly reminder about our meeting.", "Dear {n}, please remember that we are due to meet.", "{n}, a quick reminder of our meeting. See you there."]),
    ("write a welcome message for {n}", ["Welcome, {n}! We are happy to have you.", "It is great to have you with us, {n}.", "A warm welcome to you, {n}."]),
]
SMALL_TALK_OPEN = ["", "Sure. ", "Of course. ", "Certainly. ", "Here is one: ", "With pleasure. "]
SMALL_TALK_CLOSE = ["", " Feel free to change the wording.", " Would you like it shorter?", " I can make it more formal if you wish."]

BEHAVIOUR_MIX = [("call", 0.21), ("error", 0.10), ("sequential", 0.12), ("multi_turn", 0.14), ("no_call", 0.14), ("no_fit", 0.14), ("clarify", 0.15)]
DEV_MIX = [("call", 0.65), ("no_call", 0.10), ("no_fit", 0.10), ("clarify", 0.15)]


def _ref(r):
    return _code(r)


def make_tool(r: random.Random, verb=None, noun=None, extra_required: str | None = None) -> tuple[dict, dict]:
    verb = verb or r.choice(VERBS)
    noun = noun or r.choice(NOUNS)
    domain = r.choice(DOMAINS)
    n = r.choice([1, 2, 2, 3, 3, 4, 4, 5, 6])
    names = r.sample(list(PROPS), n)
    if extra_required:
        names = [extra_required] + [x for x in names if x != extra_required][: max(0, n - 1)]
    required = [p for p in names if PROPS.get(p, ("string",))[0] != "boolean"]
    required = required[: r.randint(0, min(4, len(required)))]
    if extra_required and extra_required not in required:
        required = [extra_required] + required[:3]
    props = {}
    for p in names:
        if p in PROPS:
            t, extra, desc = PROPS[p][:3]
        else:
            t, extra, desc = "string", {}, f"Identifier of the {noun}"
        props[p] = {"type": t, "description": desc, **extra}
    tail = r.choice(["", " for the user", " and returns a reference", " in the system", " on request"])
    spec = {"name": f"{verb[0]}_{domain}_{noun}"[:48], "description": f"{verb[1]} {'an' if domain[0] in 'aeiou' else 'a'} {domain.replace('_', ' ')} {noun}{tail}.",
            "parameters": {"type": "object", "properties": props, "required": [p for p in names if p in required]}}
    return spec, {"verb": verb[0], "noun": noun, "domain": domain.replace("_", " ")}


def _value(r, prop, spec):
    ps = spec["parameters"]["properties"][prop]
    if "enum" in ps:
        return r.choice(ps["enum"])
    if ps["type"] == "boolean":
        return r.random() < 0.6
    return PROPS[prop][4](r)


def _show(v):
    return " and ".join(map(str, v)) if isinstance(v, list) else str(v)


def _phrase(r, prop, v):
    if prop in BOOL_PHRASES:
        return BOOL_PHRASES[prop][0 if v else 1]
    if prop not in PROPS:
        return f"for the one with ID {v}"
    return r.choice(PROPS[prop][3]).format(v=_show(v))


def _label(prop):
    return PROPS[prop][5] if prop in PROPS else prop.replace("_", " ")


def _args(r, spec, drop: str | None = None) -> dict:
    req = spec["parameters"]["required"]
    keys = [p for p in spec["parameters"]["properties"] if p in req or r.random() < 0.5]
    return {p: _value(r, p, spec) for p in keys if p != drop}


def _act(meta):
    return f"{meta['verb']} the {meta['domain']} {meta['noun']}"


def _request(r, act, args) -> str:
    opener, end = r.choice(OPENERS)
    details = [_phrase(r, k, v) for k, v in args.items()]
    body = act + (" " + ", ".join(details) if details else "")
    text = opener + body + r.choice(ENDINGS) + end
    return text[0].upper() + text[1:]


def _protected(args: dict) -> list[str]:
    out = []
    for k, v in args.items():
        if k == "note" or isinstance(v, bool) or (k in PROPS and "enum" in PROPS[k][1]):
            continue
        out += [str(x) for x in (v if isinstance(v, list) else [v])]
    return out


def _free(args: dict) -> list[str]:
    return [args["note"]] if "note" in args else []


def _result(r, meta) -> dict:
    return {"status": r.choice(["confirmed", "completed", "queued", "accepted", "processed"]), "reference": _ref(r)}


def _done_reply(r, meta, result) -> str:
    return r.choice(CALL_OPEN) + r.choice(CALL_BODY).format(noun=meta["noun"], status=result["status"], ref=result["reference"]) + r.choice(CLOSERS)


def _exchange(r, spec, meta, args) -> list[dict]:
    res = _result(r, meta)
    return [{"role": "assistant", "tool_call": {"name": spec["name"], "arguments": args}},
            {"role": "tool", "content": res},
            {"role": "assistant", "content": _done_reply(r, meta, res)}]


def _distractors(r, meta, k) -> list[dict]:
    out = []
    while len(out) < k:
        spec, m = make_tool(r)
        if m["verb"] != meta["verb"] and m["noun"] != meta["noun"] and all(spec["name"] != o["name"] for o in out):
            out.append(spec)
    return out


def build(behaviour: str, r: random.Random) -> tuple[list[dict], list[dict], dict]:
    """(tools, messages, meta) for one item."""
    gold, meta = make_tool(r)
    extra = _distractors(r, meta, r.choice([0, 1, 1, 2, 2, 3, 4]))
    tools = extra + [gold]
    r.shuffle(tools)
    info: dict = {"gold_tool": gold["name"]}
    protected: list[str] = []
    free: list[str] = []

    def note(a):
        protected.extend(_protected(a))
        free.extend(_free(a))

    if behaviour == "multi_turn":
        while all(p in BOOL_PHRASES for p in gold["parameters"]["required"]):          # something must be able to change
            gold, meta = make_tool(r)
            tools = _distractors(r, meta, r.choice([0, 1, 1, 2])) + [gold]
            r.shuffle(tools)
        info["gold_tool"] = gold["name"]
    if behaviour in ("call", "error", "multi_turn"):
        args = _args(r, gold)
        note(args)
        msgs = [{"role": "user", "content": _request(r, _act(meta), args)}]
        if behaviour == "error":
            err = r.choice(ERRORS)
            text = r.choice(ERR_OPEN) + r.choice(ERR_BODY).format(noun=meta["noun"], err=err) + r.choice(CLOSERS[:3])
            msgs += [{"role": "assistant", "tool_call": {"name": gold["name"], "arguments": args}}, {"role": "tool", "content": {"error": err}},
                     {"role": "assistant", "content": text[0].upper() + text[1:]}]
        elif behaviour == "call" and r.random() < 0.3:
            msgs.append({"role": "assistant", "tool_call": {"name": gold["name"], "arguments": args}})
        else:
            msgs += _exchange(r, gold, meta, args)
        if behaviour == "multi_turn":
            changeable = [k for k in args if k not in BOOL_PHRASES]
            for _ in range(r.choice([1, 1, 2])):
                k = r.choice(changeable)
                args = dict(args, **{k: _value(r, k, gold)})
                note({k: args[k]})
                msgs.append({"role": "user", "content": r.choice(AGAIN).format(p=_phrase(r, k, args[k]))})
                msgs += _exchange(r, gold, meta, args)
    elif behaviour == "sequential":
        noun = meta["noun"]
        look_verb = r.choice([v for v in VERBS if v[0] in ("find", "search", "get")])
        look, lm = make_tool(r, verb=look_verb, noun=noun)
        key = f"{noun}_id"
        act_verb = r.choice([v for v in VERBS if v[0] in ("cancel", "update", "confirm", "pay", "share", "renew", "approve", "archive")])
        gold, meta = make_tool(r, verb=act_verb, noun=noun, extra_required=key)
        gold["parameters"]["required"] = [key]
        tools = _distractors(r, meta, r.choice([0, 0, 1, 2])) + [look, gold]
        r.shuffle(tools)
        info["gold_tool"] = gold["name"]
        a1 = _args(r, look)
        note(a1)
        found = {key: _ref(r), "status": "found"}
        a2 = {key: found[key]}
        res = _result(r, meta)
        msgs = [{"role": "user", "content": _request(r, f"{look_verb[0]} the {lm['domain']} {noun}", a1)[:-1] + f", then {act_verb[0]} that {noun}."},
                {"role": "assistant", "tool_call": {"name": look["name"], "arguments": a1}}, {"role": "tool", "content": found},
                {"role": "assistant", "tool_call": {"name": gold["name"], "arguments": a2}}, {"role": "tool", "content": res},
                {"role": "assistant", "content": _done_reply(r, meta, res)}]
    elif behaviour == "no_call":
        body, replies = r.choice(NO_CALL)
        who = r.choice(NAMES).split()[0]
        opener, end = r.choice(OPENERS)
        text = opener + body.format(n=who) + r.choice(ENDINGS) + end
        msgs = [{"role": "user", "content": text[0].upper() + text[1:]},
                {"role": "assistant", "content": r.choice(SMALL_TALK_OPEN) + r.choice(replies).format(n=who) + r.choice(SMALL_TALK_CLOSE)}]
        tools = extra + [gold]
        r.shuffle(tools)
        protected.append(who)
        info["gold_tool"] = None
    elif behaviour == "no_fit":
        tools = _distractors(r, meta, r.choice([1, 1, 2, 3, 4]))
        args = _args(r, gold)
        note(args)
        text = r.choice(NOFIT_OPEN) + r.choice(NOFIT_BODY).format(act=_act(meta)) + r.choice(NOFIT_CLOSE)
        msgs = [{"role": "user", "content": _request(r, _act(meta), args)}, {"role": "assistant", "content": text[0].upper() + text[1:]}]
        info["gold_tool"] = None
    elif behaviour == "clarify":
        tries = 0
        while not gold["parameters"]["required"]:
            gold, meta = make_tool(r)
            tries += 1
            tools = _distractors(r, meta, r.choice([0, 1, 2, 3])) + [gold]
            r.shuffle(tools)
        info["gold_tool"] = gold["name"]
        missing = r.choice(gold["parameters"]["required"])
        args = _args(r, gold, drop=missing)
        note(args)
        msgs = [{"role": "user", "content": _request(r, _act(meta), args)},
                {"role": "assistant", "content": r.choice(CLAR_OPEN) + r.choice(CLAR_BODY).format(label=_label(missing)) + r.choice(CLAR_CLOSE)}]
        info["missing"] = missing
        if r.random() < 0.5:
            v = _value(r, missing, gold)
            full = {k: (v if k == missing else args[k]) for k in gold["parameters"]["properties"] if k == missing or k in args}
            note({missing: v})
            p = _phrase(r, missing, v)
            reply = r.choice(FOLLOW).format(p=p[0].upper() + p[1:], v=_show(v), label=_label(missing))
            msgs.append({"role": "user", "content": reply[0].upper() + reply[1:]})
            msgs += _exchange(r, gold, meta, full)
    else:
        raise ValueError(behaviour)
    # stay inside the tools-block budget: drop distractors (never a called tool, and never the last tool)
    called = {m["tool_call"]["name"] for m in msgs if "tool_call" in m} | {info.get("gold_tool")}
    while len(tools) > 1 and sum(approx_tokens(dumps(t)) + 1 for t in tools) > MAX_BLOCK_TOKENS - 80:
        spare = [t for t in tools if t["name"] not in called]
        if not spare:
            break
        tools = [t for t in tools if t is not spare[-1]]
    info.update(protected=list(dict.fromkeys(protected)), free_text=list(dict.fromkeys(free)))
    return tools, msgs, info


def behaviour_for(i: int, seed: int, mix) -> str:
    u = (stable_hash("beh", seed, i) % 10**9) / 1e9
    acc = 0.0
    for b, share in mix:
        acc += share
        if u < acc:
            return b
    return mix[-1][0]


def item(i: int, seed: int, mix=BEHAVIOUR_MIX, prefix: str = "prog") -> dict:
    behaviour = behaviour_for(i, seed, mix)
    r = random.Random(stable_hash(prefix, seed, i))
    tools, msgs, info = build(behaviour, r)
    return make_record(f"{prefix}-{seed}-{i:06d}", "tool", behaviour, tools, msgs, "lab-programmatic-generator", generator="programmatic", **info)


def generate(n: int, seed: int, mix=BEHAVIOUR_MIX, prefix: str = "prog") -> list[dict]:
    return [item(i, seed, mix, prefix) for i in range(n)]


def template_counts() -> dict[str, int]:
    """Distinct surface frames per behaviour (RFC 4.3 floors: 150 requests, 50 replies)."""
    req = len(OPENERS) * len(ENDINGS)
    return {"request": req, "no_call_request": req * len(NO_CALL), "call_reply": len(CALL_OPEN) * len(CALL_BODY) * len(CLOSERS),
            "error_reply": len(ERR_OPEN) * len(ERR_BODY) * 3, "no_fit_reply": len(NOFIT_OPEN) * len(NOFIT_BODY) * len(NOFIT_CLOSE),
            "clarify_reply": len(CLAR_OPEN) * len(CLAR_BODY) * len(CLAR_CLOSE), "no_call_reply": len(NO_CALL) * 3 * len(SMALL_TALK_OPEN) * len(SMALL_TALK_CLOSE)}


__all__ = ["generate", "item", "build", "make_tool", "template_counts", "BEHAVIOUR_MIX", "DEV_MIX", "dumps"]

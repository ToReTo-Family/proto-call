"""Reconcile adjacent Parakeet windows on the recording timeline."""
from .segmentation import RATE


def stitch(blocks):
    results = []
    previous = []
    diagnostics = []
    for block, words in blocks:
        start = block["input_start_sample"]
        core_start, core_end = block["core_start_sample"], block["core_end_sample"]
        current = []
        for word in words:
            left = start + round(word["start_sec"] * RATE)
            right = start + round(word["end_sec"] * RATE)
            output = {**word, "start_sec": left / RATE, "end_sec": right / RATE}
            text = "".join(char for char in word["transcript"].casefold() if char.isalnum())
            current.append({"word": output, "span": (left, right), "text": text,
                            "keep": 2 * core_start <= left + right < 2 * core_end})

        used = set()
        for earlier in previous:
            a, b = earlier["span"]
            if b <= start or earlier.get("matched"):
                continue
            matches = []
            for index, later in enumerate(current):
                c, d = later["span"]
                overlap = min(b, d) - max(a, c)
                if index in used or 2 * overlap <= min(b - a, d - c):
                    continue
                first, second = earlier["text"], later["text"]
                exact = first and first == second
                short, long = sorted((first, second), key=len)
                fragment = (min(a, c) < core_start < max(b, d) and len(short) >= 3
                            and len(short) < len(long) and (long.startswith(short) or long.endswith(short)))
                if exact or fragment:
                    matches.append((bool(exact), overlap, index))
            if not matches:
                continue
            exact, _, index = max(matches)
            later = current[index]
            if not earlier["keep"] and not later["keep"] and not min(a, later["span"][0]) < core_start < max(
                    b, later["span"][1]):
                continue
            used.add(index)
            # Decide among the two observations once; context-only words can be kept
            # when both windows saw the same occurrence but assigned it across the seam.
            winner = (max((earlier, later), key=lambda item: (
                item["keep"], item["word"]["time_source"] == "parakeet_tdt"))
                if exact else max((earlier, later), key=lambda item: len(item["text"])))
            earlier["keep"] = winner is earlier
            later["keep"] = winner is later
            later["matched"] = True
            diagnostics.append({"boundary_sample": core_start, "kind": "duplicate" if exact else "fragment",
                                "left": earlier["word"], "right": later["word"], "kept": winner["word"]})
        results.extend(item["word"] for item in previous if item["keep"])
        previous = current
    results.extend(item["word"] for item in previous if item["keep"])
    return sorted(results, key=lambda word: word["start_sec"]), diagnostics

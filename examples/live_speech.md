# live speech: what the host provides

[`live_speech.py`](live_speech.py) is a spoken conversation that the visitor can interrupt. it runs offline: `python examples/live_speech.py`. `Conversation` in that file is host code to copy and adapt, not part of the package. this page is the contract around it.

## who does what

| the sdk | the host |
|---|---|
| decides which text is safe to speak (`speak_after`, `SpeechEvent`) | microphone, echo, transport, speech provider, player, page |
| stops the model and a waiting tool when the run's task is cancelled | decides that a pause or an "mhm" is not an interruption |
| gives each tool call an id (`current_tool_call()`) | one turn at a time per session |
| keeps the history (`get_messages`, `truncate_after`, `append`) | knows which words were played |

## what the host calls

| when | call |
|---|---|
| someone may be talking, with or without a partial transcript | `hear(partial)`: holds the voice. the model and the page go on |
| it was a pause, a cough or an "mhm" | `carry_on()`: the voice goes on with the next word |
| it is an interruption, but the turn is not complete yet | `await interrupt()` |
| the turn is complete | `await confirm(text)`, once per turn |
| the page reports an action as done | `confirmed(call_id)`, `False` if nobody waits for it any more |
| sound arrives from the speech provider | `audio(turn_id, chunk)`, `False` if its turn is over |

every `hear` needs one of the other three after it, or the voice stays on hold. do not cancel `confirm` or `interrupt`: they write the history. if one raises because the state store failed, call it again, and it repeats the write first.

## what the host has to provide

- **page:** `send(call_id, action)` and `withdraw(call_id)`. return the `call_id` with the acknowledgement, and send that only once the page has changed. a withdrawn action may still have happened.
- **speech:** `request(turn_id, text)` and `cancel(turn_id)`. tag the sound with its `turn_id`.
- **player:** `play`, `pause`, `resume`, and `await stop()`, which drops what is queued and returns the words that were played. the next turn waits for it, so give it your own time limit, and return what you last know instead of raising.

## what the next turn knows

`Conversation` rewrites the saved reply before the next turn starts: the words that were played, then a note such as `[stopped here; show apps: done]`. a reply that was complete and heard to its end keeps its text and gets only the actions. an action is "done" only if the page confirmed it in time, while its turn was running.

## when text is spoken early

with `tool_mode=ToolMode.NATIVE` and `stream=True`, name a tool in `speak_after` if the model should answer once it has succeeded. the request after a step that called only such tools, all successfully, does not allow tool calls (`tool_choice="none"`), so its text is spoken phrase by phrase while the model writes. apart from a request that offers no tools at all (unless `require_tool_before_final` could still reject the answer), the phrases come when the answer is complete in every other case, which includes a direct answer while tools are on offer.

that rests on the provider keeping to `tool_choice="none"`. if one sends a tool call after text that was already spoken, the call is not run. text the model writes in its answer is spoken as it is, so use a model or server that keeps reasoning and tool-call markup out of it.

an answer that is cut off, filtered or dropped is not spoken to its end: phrases that already went out stand, and nothing more follows. a direct answer while tools are on offer has sent none by then, so the visitor hears nothing. `FinalEvent.finish_reason` is then `"length"`, `"content_filter"`, `"error"` or `"in_progress"`, and it is up to the host to say something, such as asking the visitor to try again. a refusal in openai's `refusal` field comes as `"content_filter"` (`"length"` when it was cut off) and is held back the same way.

## not in the example

real speech, echo, network loss, saying something when an answer was cut off, a run that raises (watch the turn's task), closing a conversation, more than one process per session, and checking who sent an acknowledgement.

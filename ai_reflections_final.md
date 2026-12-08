# AI reflections
Phase II AI-aided pair:
Deniz Ekmekcioglu, k11908401 | 
XXX Hassan Ali, k12403856 XXX

The human-only pair took a smart, focused approach: 30 examples from May and June, one notebook, and two plots. They mapped the model's internal state onto a 2D chart to see if days with similar internal states had similar forecast errors. Because their setup was so clear, they got a clean, definitive answer: the model separates weekdays from weekends.

I asked a different question. Instead of just observing the model's states, I wanted to know what it actually relies on to make predictions. So I started turning off specific inputs to see if the forecast changed. That led to our main takeaway: the model registers rain, but it doesn't actually use it just because the model sees something doesn't mean it acts on it. I also found that its long-term memory lives in one specific type of memory cell.

Ultimately, both approaches were valuable. The human-only pair asked if similar states meant similar errors, and their focused setup answered that cleanly. I asked what the model actively uses, which naturally required a heavier setup because I had to alter the inputs rather than just compare existing ones.

The visualization choices reflect that difference. Their projection and neighbour scatter are readable,static and honest. Our article way is more interactive: a reader board, focus mode, linked views of the forecast and the model's internals, and a drill-down explorer. That interaction is a real contribution, but interactability is not automatically better in all cases. Their two plots make one claim easy to check. Our article makes exploration easier, but it also has more surface for bugs and needs more verification.

AI gave us breadth: more examples, more methods, more figures. The human-only pair chose one focused question and answered it directly. But on speed, AI got us to a first draft much faster, but checking and rebuilding cost way more time. I can not claim that the AI route was simply faster, as it took way longer in the end. It moved the work from writing to verifying, but it still allowed us to created way more.

The human-only pair was appropriately cautious: their notebook says what the projection shows and what the neighbour check does not show. Our AI-assisted drafts were more confident and sometimes wrong in earlier drafts. After the audit I trusted only numbers tied to a saved result. The human-only version is a good example of how much a small, well-chosen analysis can establish. Our article is a good example of how much more becomes possible when the analysis is broader, but also how much more has to be checked and verified.

If I had to choose one lesson, it is that AI is excellent at expanding the search space. But it is often poor at knowing when an answer is falling apart as it gives mostly confident answers even though there might not be any evidence behind it or the claim is just obviously wrong. The human-only pair supplied a useful reminder that a clear question and a small piece of evidence can also be valuable.

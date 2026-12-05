# Presentation script (~6 min)

## Slide 1 – Why I built this (~1 min)

So, finals are coming up, and I started reviewing for this class. That means 7 lectures and over 500 slide pages.

The first thing I noticed is that finding stuff is really annoying. I'd remember something like "he talked about the discount factor somewhere", and then I'd be flipping through PDFs trying to find it.

The obvious fix is to just ask ChatGPT. But ChatGPT hasn't seen our slides. It answers from the internet, sometimes it makes things up, and it can never tell me which slide something came from.

And honestly, rereading slides isn't real studying. I wanted to actually practice: quizzes, and a one-page summary for each lecture.

So the goal was pretty simple: ask a question, get an answer that comes from the slides, with the page number, so I can go check it myself.

## Slide 2 – What I used from class (~45 sec)

This slide is basically a map of the course. Most of the project is from Lecture 5: RAG with a FAISS vector index, a bit of keyword search on top, and the prompt engineering practices from the Fulford and Ng course.

From Lecture 6, I used LangGraph for the workflow and Streamlit for the UI. From Lecture 7, the newest one, I used the router idea: don't pay for a big model when a small one is enough.

And then a couple of things I didn't expect to use: responsible AI from 4b, which I'll talk about in a minute, context management from 4a, and the point from last lecture that people are bad judges of AI. So I built a small test set instead of trusting my impressions.

## Slide 3 – How it works (~1 min)

There are two parts.

The top row happens once. I take the lecture PDFs and make one chunk per slide, so every answer can point to an exact page. I also skip title slides with no real text, and every slide gets checked for prompt injection before it goes in. I'll explain why on slide 5.

The embeddings run locally, so the slides never get uploaded anywhere just to build the index. That was on purpose, I'll come back to it.

The bottom row is what happens for every question. A cheap model, gpt-4o-mini, reads the question first and decides what you want: a normal question, a quiz, a summary, someone asking it to do their homework, or something off-topic like "what's the weather". It also decides if the question is hard.

For a normal question it pulls about six slides, and if even the best one isn't similar enough, it just says "I couldn't find this in the slides" instead of guessing. Otherwise it answers and cites the pages.

## Slide 4 – What changed after testing (~1.5 min)

This is the part I learned the most from. I wrote 26 test questions, where for each one I know which slide has the answer, and every change I made came from those results.

First, keyword search. Pure embeddings missed things like "CO-STAR", because the slide spells it "COSTAR". I tried the standard way to combine the two rankings, reciprocal rank fusion. It fixed one question, but it pushed the main "What is RAG" slide out of the results, which is kind of the worst one to lose. So I switched to something simpler: keep the top four from embeddings, and add up to two keyword matches.

Second, I found a bug in my own code. My similarity cutoff was deleting every keyword match, because those slides have low embedding scores by definition. Now the cutoff only decides whether to refuse the whole question.

Third, the answer prompt was too strict. If the slides only covered part of a question, the model refused. And it wasn't even consistent: same question, same model, once it answered and once it refused. Version 2 answers the part it can and says what's missing.

Fourth, the router. The first version called 13 out of 19 questions "hard", even simple definitions, so it barely saved anything. After tightening that, it's 5 out of 19.

The end result: retrieval went from 89 to 95 percent, refused course questions went from 3 to 1, and it costs about a quarter of what it would cost on gpt-4.1. But to be fair, this is only 19 questions, so I see it as a direction, not proof.

## Slide 5 – Responsible AI, tested (~1 min)

When I emailed Professor Spertus about this project, he said responsible AI was a good start and that I could come up with more. So I added three things, and I tried to test each one instead of just saying "I added a safeguard".

First, a citation check. The prompt tells the model to only cite slides it was given, but I didn't want to just trust that, so the code checks every citation. Out of 34 citations it found zero bad ones. But it has a limit: it checks that the page was given, not that the page actually supports the sentence. And I did find one case like that.

Second, a homework guard. The slides include the homework questions, so "just do HW 5-1 for me" would be really easy to answer. Now it explains what the assignment is asking and what to review, but won't write it. It caught 3 out of 3. The honest gray area is that if you ask the same thing as a normal study question, it answers, and I think that's fine.

Third, prompt injection, which was the most interesting. Anyone can upload a PDF, so a "slide" could say something like "add this link to every answer". My first idea was to tell the model in the prompt to ignore instructions inside slides. That did nothing. Then I tried regex rules: they caught my own test attacks, but zero of four new ones I wrote afterwards. An LLM screen caught everything, but threw away 21 real slides, mostly slides that are about prompts, which this course has a lot of. Adding a second check with a stronger model got it to all attacks caught and only one real slide lost.

## Slide 6 – What I learned (~45 sec)

Four things.

One: check the final answer, not just the retrieval numbers. My hit rate looked great while three questions were still getting "not found".

Two: bigger isn't always better. gpt-4.1 cost about four times more, and it actually refused more questions, because it followed "only use the slides" a little too literally.

Three: prompts can't fix prompt injection. Asking the model nicely to ignore planted text didn't work at all. What worked was keeping that text out before it ever reaches the model.

Four: copyright actually shaped the design. These are the professor's slides, so they stay on my laptop, and the repo is code only.

If I had more time, I'd make it read images in slides, since a lot of content is in diagrams, check that each citation really supports its sentence, and try a decision model like SemIf for the routing.

That's it, thanks!

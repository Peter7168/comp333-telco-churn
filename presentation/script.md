# Speaking script

About 1 minute per slide (7 minutes), then a 3-minute demo, then questions. The same text is in the speaker notes of `slides.pptx`.

## Cover

Hi everyone, we're Team 8. Our project is about a phone and internet company, and we try to predict which customers are going to cancel. We built it step by step with the help of two LLMs, Claude and Codex, and checked everything they told us.

## 1. Task, data, metric and baseline

We have 7,043 customers from two IBM sources, 8 files in total, and about a quarter of them left.

We score everything with F1 on the customers who leave. We didn't use accuracy, because if you just say "nobody leaves" you already get 73% accuracy, and that's useless.

Before doing any cleaning, our model gets an F1 of 0.699. That's our baseline. We also kept 1,409 customers aside from the very start to test on.

The rest of the talk is about how we used the two LLMs and where we didn't trust them.

## 2. The two LLMs and the dataset-awareness check

We used Claude Opus 5.5 and Codex with gpt-6.3-astra, and we gave them the exact same questions.

First we wanted to know if they already knew our dataset. So with no files at all, we asked them to describe it. Both got everything right from memory: 7,043 rows, the churn rate, even the 11 blank values.

Then we gave them 3 real rows and asked them to fill in the rest. Both refused, which is good, they didn't make stuff up.

So they know the dataset in general, but not row by row. That means some of their advice might come from memory and not from our files, so we double-checked every number they gave us. And before asking them to predict, we replaced the customer IDs with row numbers so they couldn't just remember the answers.

## 3. One case where the LLM was wrong

This is the part we're most proud of.

The two sources sometimes disagree. For example, 265 customers are on a monthly contract in one source and a yearly contract in the other.

Claude told us to take the second source's value. Codex told us to keep both. And honestly, if you only look at the score, they look right. F1 goes from 0.699 up to 0.73.

But when we looked closer, all 265 of those customers stayed. Every single one. That's not real information, that's the answer leaking into the data. A new customer would never come with that kind of hint.

So we said no, and we kept source 1. Lower score, but honest. The lesson for us was: a higher score doesn't mean the LLM is right.

## 4. Improvement table

Here's the table the prof asked for. We start at 0.699 and add one step at a time.

Cleaning: we filled the blanks and capped the outliers. On the test set it went a bit down, to 0.680.

Transformation: scaling and encoding. 0.694, so pretty much the same.

Feature selection: we dropped the city column. Both LLMs suggested that one, we tested it, and we got the same score with 65 columns instead of over 1,100. So it's simpler for the same result.

Why are the changes so small? Our model is a tree model, and trees don't really care about scaling or outliers. When we tried a simpler model, logistic regression, the same steps took it from 0.63 to 0.68, so they do work, just not on trees.

And all these differences are smaller than our margin of error, so we're not going to pretend they're big wins.

## 5. Two-LLM comparison: how using both helped

Now Claude against Codex. Same questions to both.

Most of the time they agreed: keep the outliers, drop the city column, same kind of encoding. When they agreed we still tested it, because two LLMs agreeing doesn't make it true.

Where they really differed was the conflicting values from the last slide. And funny enough, both of them were wrong, just in different ways.

So we gave Claude Codex's answer and asked it to review it. While reviewing it, Claude went back, looked at the data again, and changed its own advice to "keep source 1", which is exactly what we had decided.

So yes, using two of them helped. Each one caught the other's mistake. Codex was also a bit better at predicting directly, 0.685 against 0.666 for Claude, and we'll see why on the next slide.

## 6. Our pipeline vs. direct LLM prediction

Here we gave each LLM the training data with the answers, and the test customers without the answers, and just said: predict.

Neither of them guessed one by one. Both wrote code and built their own small model.

Our pipeline got 0.699, Codex 0.685, Claude 0.666.

Why did Claude lose? It used the default cutoff, which is good for accuracy but not for F1. It missed 142 of the 374 people who left. Codex adjusted its cutoff, so it caught more.

Our model gives more weight to the people who leave, so it catches 290 of them, and that's what F1 rewards.

To be fair, the gap with Codex is small. With code, an LLM gets close to a basic trained model. But it didn't beat ours.

## 7. Verification and one lesson learned (+ demo)

Last slide. How do we know our 0.699 is real?

We kept the 1,409 test customers aside from the very start and only used them once, at the end. Our margin of error is about 0.66 to 0.73. And when we trained the same model on shuffled answers, it only got 0.32, so our model is really learning something.

What we learned: a higher score doesn't mean the LLM is right. The best-scoring suggestion we got was a leak. LLMs are really good at giving you a checklist, like "watch out for these leaky columns", but the final call has to be ours.

Everything is on GitHub, every prompt and every answer, and the Colab runs the whole thing. Now we'll show you a quick demo, and then we're happy to take questions.

--- DEMO (about 3 minutes) ---
1. Open the Colab. Run everything once before the presentation so the outputs are already there.
2. Scroll to "Step 3: Feature selection" and run that cell again. Say: "This is the step where both LLMs told us to drop the city column. Watch the score."
3. Point at the output: "Same F1, 0.699, but 65 columns instead of over 1,100."
4. Open GitHub, go to prompts/05_feature_selection. Show claude/response.md and codex/response.md: "here's where each one recommended it". Then decision.md: "and here's how we checked it and what we decided".

## Questions

Thanks for listening, we're happy to take your questions.

If asked "why did you reject the LLM's advice on the contract?": all 265 customers whose contract differs between the sources stayed, so that column carries the answer. It's a leak.
If asked "why F1?": only 26.5% leave, so accuracy rewards saying "nobody leaves".
If asked "why are the improvements so small?": our final model is a tree model, and trees don't care about scaling or outliers. Logistic regression goes from 0.63 to 0.68 with the same steps.
If asked "why did the LLMs lose at predicting?": they used their own small models with a default cutoff and missed more of the leavers. Our model weights the leavers, which F1 rewards.

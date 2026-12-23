# Checkpoint 2: prediction, written before changing the code

**Baseline:** 9 of 13 correct. Misses: Q05, Q11, Q12, Q13.

**Miss examined: Q11**, "a person in a black jacket, green shoes and a high bun bending over a bag on
the floor". The baseline chose V1 at 17.5 s, a different video. The person is in V4 at 26-35 s.

**Why I think it happened:** the model shrinks a 1920x1080 frame to 256x256. The person is about
170 pixels wide in the footage, so about 23 after shrinking. The green shoes become about 4 pixels, less
than one 16x16 block of the model. The clues in the question are too small to see.

**The one change:** also index 8 overlapping square crops of each frame. Things in a crop appear about
3 times wider than in the full frame. Score = average of the full frame and its best crop.

**Predictions**
- Q11 moves to V4, between 26 and 35 s.
- Q12 is likely to improve, because the reaching person is also small.
- Q13 may stay wrong: the action lasts under one second, and one frame cannot show "getting up" clearly.
- Q05 stays wrong: its problem is the word "bicycle", not size.
- Risk: Q10 could get worse, because no crop shows the person and the entire block of chairs.
- Cost: 9 times more vectors, so a 9 times larger index and clearly slower indexing.

# Second prediction, written after the crop result and before running it

Crops scored 8 of 13 against 9 of 13. They moved Q12 and Q13 closer, but broke Q10 by hiding the scene.

**Change:** no crops. Use the same model family with a larger input (384 or 512 instead of 256).
- Q10 stays correct, because the whole scene is visible.
- Q12 should improve. Q11 might, but it is a long and detailed question.
- Q05 and Q13 probably stay wrong, because they depend on time and not on detail.
- Cost: the same number of vectors, with slower indexing than 256 but faster than crops.

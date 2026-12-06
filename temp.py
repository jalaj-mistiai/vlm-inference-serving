# One shelf per layer, already holding the 3-token manual (slots 0, 1, 2)
shared_shelf = ["M0", "M1", "M2"]

# Request 1 appends its question -> lands at slots 3, 4
req1_start = len(shared_shelf)  # 3
shared_shelf.extend(["R1_Q0", "R1_Q1"])

# Request 2 appends its question -> lands at slots 5, 6 (WRONG! Should start at 3)
req2_start = len(shared_shelf)  # 5
shared_shelf.extend(["R2_Q0", "R2_Q1"])

print("Shelf now has:", shared_shelf)
print("Req 2 sees before its question:", shared_shelf[:req2_start])
print("Req 2 thinks its question starts at slot:", req2_start)

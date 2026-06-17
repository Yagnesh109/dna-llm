from dataset import get_batch

xb, yb = get_batch(batch_size=4)

print("X batch shape:", xb.shape)
print("Y batch shape:", yb.shape)

print("\nSample X:")
print(xb[0])

print("\nSample Y:")
print(yb[0])
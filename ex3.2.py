
def lerp(x1, x2, y1, y2, x):
   
    return y1 + (y2 - y1) * (x - x1) / (x2 - x1)



def linear_spline(xs, ys, x):
   
    # Поиск интервала [xi, xi+1]
    for i in range(len(xs) - 1):
        if xs[i] <= x <= xs[i + 1]:
            return lerp(xs[i], xs[i+1], ys[i], ys[i+1], x)

    # На случай погрешностей
    return ys[-1]


xs = [0, 1, 2, 3]
ys = [0, 2, 1, 4]


x = 2.7

# Линейная интерполяция между двумя точками
y_lerp = lerp(xs[1], xs[2], ys[1], ys[2], 1.5)
print("lerp(1.5) =", y_lerp)

# Линейный сплайн
y_spline = linear_spline(xs, ys, x)
print("linear_spline(2.7) =", y_spline)

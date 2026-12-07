
import streamlit as st
import numpy as np
import joblib
import matplotlib.pyplot as plt

# Load Q-Table
q_table = joblib.load('robot_q_table.pkl')

st.title("Smart Robot Path Finder")

st.write(
    "View the route learned by the robot using Q-Learning."
)

grid_size = 5

start = (0, 0)
goal = (4, 4)

obstacles = [(1, 1), (2, 1), (3, 3)]

actions = {
    0: (-1, 0),
    1: (1, 0),
    2: (0, -1),
    3: (0, 1)
}

def get_state(position):
    return position[0] * grid_size + position[1]

if st.button("Show Learned Robot Path"):

    position = start
    path = [position]
    visited = {position}

    for step in range(25):

        state = get_state(position)

        action = np.argmax(q_table[state])

        move = actions[action]

        new_position = (
            position[0] + move[0],
            position[1] + move[1]
        )

        if not (
            0 <= new_position[0] < grid_size and
            0 <= new_position[1] < grid_size
        ):
            break

        if new_position in obstacles:
            break

        if new_position in visited:
            break

        position = new_position
        path.append(position)
        visited.add(position)

        if position == goal:
            break

    # Display path
    st.write("Learned Robot Path:")
    st.write(path)

    # Draw grid
    fig, ax = plt.subplots(figsize=(6, 6))

    grid = np.zeros((grid_size, grid_size))

    for obstacle in obstacles:
        grid[obstacle] = -1

    ax.imshow(grid, cmap='RdYlGn', origin='upper')

    rows = [p[0] for p in path]
    cols = [p[1] for p in path]

    ax.plot(cols, rows, marker='o', linewidth=3)

    ax.scatter(0, 0, color='blue', s=150, label='Start')
    ax.scatter(4, 4, color='green', s=150, label='Goal')

    ax.set_xticks(range(5))
    ax.set_yticks(range(5))
    ax.grid(True)
    ax.legend()

    st.pyplot(fig)

    if position == goal:
        st.success("Robot reached the destination!")
    else:
        st.warning("Robot did not reach the destination.")

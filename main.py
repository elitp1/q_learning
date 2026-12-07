from enum import IntEnum
from random import random

import numpy as np

import pandas as pd


class Direction(IntEnum):
    UP = 0
    DOWN = 1
    LEFT = 2
    RIGHT = 3


INITIAL_EPSILON = 1
EPSILON_DECAY_RATE = 0.001
NUM_OF_EPISODES = 3000
MAX_MOVES_PER_EPISODE = 3000
LEARNING_RATE = 0.5
DISCOUNT = 0.9


def create_maze():
    maze = np.full((10, 10), ' ')
    maze[0][0] = '*'
    maze[0][3] = '#'
    maze[1][0] = '#'
    maze[2][1] = '#'
    maze[1][3] = '#'
    maze[3][1] = '#'
    maze[3][4] = '#'
    maze[2][4] = '#'
    maze[5][3] = '#'
    maze[5][4] = '#'
    maze[9][8] = '#'
    maze[9][9] = '$'

    return maze


def print_maze(maze):
    for i in range(maze.shape[0]):
        for j in range(maze.shape[1]):
            print(maze[i][j], end=" | ")
        print("\n")


def print_q_table(Q):
    for i in range(Q.shape[0]):
        for j in range(Q.shape[1]):
            print(round(np.max(Q[i][j]), 1),  Direction(np.argmax(Q[i][j])).name, end=" | ")
        print("\n")

def find_next_move(origin_point, epsilon, Q):
    rnd = random()
    if rnd < epsilon:
        selected_path = int(random()*4)
    else:
        q_values = Q[origin_point[0], origin_point[1]]
        best_actions = np.flatnonzero(q_values == np.max(q_values))
        selected_path = np.random.choice(best_actions)
    next_point = [0, 0]
    if Direction(selected_path) == Direction.UP:
        next_point[0] = origin_point[0] - 1
        next_point[1] = origin_point[1]
    if Direction(selected_path) == Direction.DOWN:
        next_point[0] = origin_point[0] + 1
        next_point[1] = origin_point[1]
    if Direction(selected_path) == Direction.LEFT:
        next_point[1] = origin_point[1] - 1
        next_point[0] = origin_point[0]
    if Direction(selected_path) == Direction.RIGHT:
        next_point[1] = origin_point[1] + 1
        next_point[0] = origin_point[0]
    return tuple(next_point), selected_path


def point_hit_the_wall(point, maze):
    return maze[point[0], point[1]] == "#"


def point_is_out_of_boarder(point,maze_length, maze_width):
    return (point[0] < 0 or
            point[0] > maze_length - 1 or
            point[1] < 0 or
            point[1] > maze_width - 1)


def train_maze(maze):
    reached = stuck = out_of_board = avg_moves = 0
    results_table = pd.DataFrame(pd.DataFrame(data={"episodes:": [0], "reached": [reached], "stuck": [stuck],
                                                    "out_of_board": [out_of_board], "avg.moves": [avg_moves/100]}))
    maze_length = maze.shape[0]
    maze_width = maze.shape[1]
    Q = np.zeros((maze_length, maze_width, 4))
    epsilon = INITIAL_EPSILON
    for episode in range(NUM_OF_EPISODES): #episodes
        current_point = (0, 0)
        for moves in range(MAX_MOVES_PER_EPISODE):
            new_point_and_direction = find_next_move(current_point, epsilon, Q)
            previous_point = current_point
            current_point = new_point_and_direction[0]
            current_action = new_point_and_direction[1]
            if point_is_out_of_boarder(current_point, maze_length, maze_width):
                Q[previous_point[0], previous_point[1], current_action] += (
                        LEARNING_RATE * (-10 + DISCOUNT*np.max(Q[previous_point[0], previous_point[1]])
                                         - Q[previous_point[0], previous_point[1], current_action]))
                out_of_board += 1
                current_point = previous_point
                continue
            if maze[current_point[0], current_point[1]] == "$":
                Q[previous_point[0], previous_point[1], current_action] += (
                        LEARNING_RATE * (100 - Q[previous_point[0], previous_point[1], current_action]))
                reached += 1
                break
            if point_hit_the_wall(current_point, maze):
                Q[previous_point[0], previous_point[1], current_action] += (
                        LEARNING_RATE * (-10 + DISCOUNT*np.max(Q[current_point[0], current_point[1]])
                                         - Q[previous_point[0], previous_point[1], current_action]))
                stuck += 1
                current_point = previous_point
                continue
            Q[previous_point[0], previous_point[1], current_action] += \
                (LEARNING_RATE*(-1 + DISCOUNT*np.max(Q[current_point[0], current_point[1]])
                                 - Q[previous_point[0], previous_point[1], current_action]))

        avg_moves += moves + 1
        if (episode+1) % 100 == 0 or episode+1 == NUM_OF_EPISODES:
            current_results = pd.DataFrame(data={"episodes:": [f"{episode+1}"],"reached":[reached], "stuck": [stuck], "out_of_board": [out_of_board], "avg.moves": [avg_moves/100]})
            results_table = pd.concat([results_table, current_results], ignore_index=True)
            reached = stuck = out_of_board = avg_moves = 0
        epsilon = max(EPSILON_DECAY_RATE, epsilon - EPSILON_DECAY_RATE)
    return Q, results_table


maze = create_maze()
q_table, results_table = train_maze(maze)
print(results_table)
print_q_table(q_table)


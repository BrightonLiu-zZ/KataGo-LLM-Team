// GTP engine for the v6 play model (exp06b): Go GUI <-> OpenAI-compatible server.
//
// The prompt must stay byte-identical to the one the model was trained on, which
// src/rank_eval/play_v6.py and llm_gtp.py build. test_gtp_proxy_v6.py checks that.
// What changed from gtp_proxy_v4.cpp:
//   * the v6 system prompt;
//   * "Valid empty coordinates" lists only legal moves (no suicide, no ko);
//   * "Last moves" holds the last 8 moves, as in training, not the whole game;
//   * no "/no_think": the GGUF's own chat template keeps thinking off.
//
// Usage: gtp_proxy_v6 [--host H] [--port P] [--model NAME]
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#endif
#include <iostream>
#include <string>
#include <sstream>
#include <vector>
#include <array>
#include <algorithm>
#include <regex>
#include <cctype>
#include <cstring>

#include "include/nlohmann/json.hpp"
#include "include/httplib.h"

using namespace std;
using json = nlohmann::json;

// ===================== Board Constants =====================

static const int BOARD_SIZE = 9;
static const char VALID_COLS[] = "ABCDEFGHJ"; // skip I
static const size_t HISTORY_WINDOW = 8;       // moves shown to the model, as in training

enum Cell : char { EMPTY = '.', BLACK = 'X', WHITE = 'O' };

// ===================== Board Engine =====================

struct Board {
    array<array<char, BOARD_SIZE>, BOARD_SIZE> grid;  // grid[row][col], row 0 = row 1 (bottom)
    vector<pair<string, string>> move_history;        // ("B","D4"), ("W","E5"), ...
    int ko_row = -1, ko_col = -1;                     // point the next player may not retake

    Board() { clear(); }

    void clear() {
        for (auto& row : grid)
            row.fill(EMPTY);
        move_history.clear();
        ko_row = ko_col = -1;
    }

    // Convert GTP coordinate (e.g. "D4") to internal (col, row) indices.
    // Returns false if the coordinate is invalid or "pass".
    bool parse_coord(const string& coord, int& col, int& row) const {
        if (coord.size() != 2) return false;
        char c = toupper(coord[0]);
        const char* p = strchr(VALID_COLS, c);
        if (!p) return false;
        col = static_cast<int>(p - VALID_COLS);
        row = atoi(coord.c_str() + 1) - 1;  // "1" -> index 0
        if (row < 0 || row >= BOARD_SIZE || col < 0 || col >= BOARD_SIZE)
            return false;
        return true;
    }

    static char color_to_cell(const string& color) {
        char c = toupper(color[0]);
        return (c == 'B') ? BLACK : WHITE;
    }

    static char opponent(char cell) {
        return (cell == BLACK) ? WHITE : BLACK;
    }

    // Flood-fill to find a connected group and its liberty count.
    void flood(int r, int c, char stone,
               vector<pair<int,int>>& group,
               int& liberties,
               array<array<bool, BOARD_SIZE>, BOARD_SIZE>& visited) const {
        if (r < 0 || r >= BOARD_SIZE || c < 0 || c >= BOARD_SIZE) return;
        if (visited[r][c]) return;
        if (grid[r][c] == EMPTY) { liberties++; visited[r][c] = true; return; }
        if (grid[r][c] != stone) return;
        visited[r][c] = true;
        group.push_back({r, c});
        flood(r-1, c, stone, group, liberties, visited);
        flood(r+1, c, stone, group, liberties, visited);
        flood(r, c-1, stone, group, liberties, visited);
        flood(r, c+1, stone, group, liberties, visited);
    }

    // Remove a group (set cells to EMPTY).
    void remove_group(const vector<pair<int,int>>& group) {
        for (auto [r, c] : group)
            grid[r][c] = EMPTY;
    }

    void group_at(int r, int c, vector<pair<int,int>>& group, int& liberties) const {
        array<array<bool, BOARD_SIZE>, BOARD_SIZE> visited{};
        group.clear();
        liberties = 0;
        flood(r, c, grid[r][c], group, liberties, visited);
    }

    // Put a stone on an empty point and remove what it captures. Returns the
    // number of opponent stones captured. A suicide removes the group itself.
    int place(int row, int col, char stone) {
        static const int dr[] = {-1, 1, 0, 0};
        static const int dc[] = {0, 0, -1, 1};
        const char opp = opponent(stone);
        grid[row][col] = stone;

        int captured = 0;
        vector<pair<int,int>> group;
        int liberties = 0;
        for (int d = 0; d < 4; d++) {
            int nr = row + dr[d], nc = col + dc[d];
            if (nr < 0 || nr >= BOARD_SIZE || nc < 0 || nc >= BOARD_SIZE) continue;
            if (grid[nr][nc] != opp) continue;
            group_at(nr, nc, group, liberties);
            if (liberties == 0) {
                captured += static_cast<int>(group.size());
                remove_group(group);
            }
        }
        group_at(row, col, group, liberties);
        if (liberties == 0) remove_group(group);
        return captured;
    }

    // Empty, not the ko point, and not suicide.
    bool is_legal(int row, int col, char stone) const {
        if (grid[row][col] != EMPTY) return false;
        if (row == ko_row && col == ko_col) return false;
        Board after = *this;
        after.place(row, col, stone);
        return after.grid[row][col] == stone;
    }

    // Apply a move. strict = our own move, which must be fully legal. Moves from
    // the GUI only need an empty point, so the board follows the real game.
    bool play(const string& color, const string& coord, bool strict = false) {
        string upper_coord = coord;
        for (auto& ch : upper_coord) ch = static_cast<char>(toupper(ch));
        if (color.empty()) return false;
        const string short_color = (toupper(color[0]) == 'B') ? "B" : "W";

        if (upper_coord == "PASS") {
            move_history.push_back({short_color, "pass"});
            ko_row = ko_col = -1;
            return true;
        }

        int col, row;
        if (!parse_coord(upper_coord, col, row)) return false;
        if (grid[row][col] != EMPTY) return false;
        const char stone = color_to_cell(color);
        if (strict && !is_legal(row, col, stone)) return false;

        const auto before = grid;
        const int captured = place(row, col, stone);

        // Simple ko: one stone captured by a lone stone left with one liberty.
        ko_row = ko_col = -1;
        if (captured == 1 && grid[row][col] == stone) {
            vector<pair<int,int>> group;
            int liberties = 0;
            group_at(row, col, group, liberties);
            if (group.size() == 1 && liberties == 1) {
                for (int r = 0; r < BOARD_SIZE; r++)
                    for (int c = 0; c < BOARD_SIZE; c++)
                        if (before[r][c] != EMPTY && grid[r][c] == EMPTY) { ko_row = r; ko_col = c; }
            }
        }

        move_history.push_back({short_color, upper_coord});
        return true;
    }

    // ---- Rendering ----

    string render_ascii() const {
        ostringstream os;
        os << "[Current 9x9 Board State]\n";
        os << "   A B C D E F G H J\n";
        for (int r = BOARD_SIZE - 1; r >= 0; r--) {
            os << " " << (r + 1);
            for (int c = 0; c < BOARD_SIZE; c++)
                os << " " << grid[r][c];
            os << "\n";
        }
        return os.str();
    }

    string render_move_history() const {
        const size_t n = move_history.size();
        const size_t first = n > HISTORY_WINDOW ? n - HISTORY_WINDOW : 0;
        ostringstream os;
        for (size_t i = first; i < n; i++) {
            if (i > first) os << "; ";
            os << move_history[i].first << " " << move_history[i].second;
        }
        return os.str();
    }

    // Legal moves for one side, sorted by (row asc, col asc) as in training.
    string render_valid_coords(char stone) const {
        ostringstream os;
        bool first = true;
        for (int r = 0; r < BOARD_SIZE; r++) {
            for (int c = 0; c < BOARD_SIZE; c++) {
                if (is_legal(r, c, stone)) {
                    if (!first) os << ", ";
                    os << VALID_COLS[c] << (r + 1);
                    first = false;
                }
            }
        }
        return os.str();
    }

    // Build the full user prompt matching the v6 training format.
    string build_user_prompt(const string& color_to_play) const {
        const char stone = color_to_cell(color_to_play);
        const string full_color = (stone == BLACK) ? "Black" : "White";

        ostringstream os;
        os << render_ascii();
        os << "\nLast moves: " << render_move_history() << "\n";
        os << "\nPlayer to move: " << full_color << ". \n";
        os << "Analyze the board, then pick a move and explain your reasoning.\n";
        os << "\nValid empty coordinates: [" << render_valid_coords(stone) << "]";
        return os.str();
    }
};

// ===================== LLM Interface =====================

static const char* SYSTEM_PROMPT =
    "You are a 9x9 Go (Weiqi) player. "
    "Board notation: '.' = empty, 'X' = Black, 'O' = White. "
    "Columns: A-J (no I). Rows: 1 (bottom) to 9 (top). "
    "You MUST only play on a coordinate listed in the valid coordinates.\n\n"
    "Respond in exactly this format:\n"
    "REASONING:\n"
    "GROUPS: every group on the board as COLOR{stones}=liberties, in row order from row 1\n"
    "THREATS: every group in atari and what can be done about it, or 'own groups safe'\n"
    "CANDIDATES: up to three moves, each with what it does and the score it gains\n"
    "PLAN: one sentence\n"
    "MOVE: [coordinate, e.g. D4, or PASS]";

// LM Studio's name for the loaded model. If LM Studio reports an unknown model,
// pass the name it shows with --model instead of rebuilding.
static string g_model = "qwen3-8b-go-v6b-Q4_K_M.gguf";
static string g_host  = "localhost";
static int    g_port  = 1234;

static string trim(const string& s) {
    auto start = s.find_first_not_of(" \t\r\n");
    if (start == string::npos) return "";
    auto end = s.find_last_not_of(" \t\r\n");
    return s.substr(start, end - start + 1);
}

// Remove <think>...</think> blocks, returning only the visible model output.
static string strip_think_tags(const string& text) {
    string result = text;
    while (true) {
        size_t start = result.find("<think>");
        if (start == string::npos) break;
        size_t end = result.find("</think>", start);
        if (end == string::npos) break;
        result.erase(start, end + 8 - start); // 8 = strlen("</think>")
    }
    return trim(result);
}

// Extract the coordinate from "MOVE: D4" (same pattern as llm_gtp.py)
static string extract_move(const string& text) {
    regex re(R"(MOVE:\s*\**\s*([A-HJ][1-9]|PASS))", regex::icase);
    smatch m;
    if (regex_search(text, m, re)) {
        string mv = m[1].str();
        for (auto& ch : mv) ch = static_cast<char>(toupper(ch));
        return mv == "PASS" ? "pass" : mv;
    }
    return "";  // no readable move
}

static string ask_local_llm(Board& board, const string& color_to_play) {
    string user_prompt = board.build_user_prompt(color_to_play);

    json payload = {
        {"model", g_model},
        {"messages", json::array({
            {{"role", "system"}, {"content", SYSTEM_PROMPT}},
            {{"role", "user"},   {"content", user_prompt}}
        })},
        {"temperature", 0.6},   // the ladder's sampling settings (src/eval/ladder.py)
        {"top_p", 0.95},
        {"max_tokens", 512},
        {"chat_template_kwargs", {{"enable_thinking", false}}}
    };

    httplib::Client cli(g_host, g_port);
    cli.set_read_timeout(300);

    auto res = cli.Post("/v1/chat/completions", payload.dump(), "application/json");

    if (res && res->status == 200) {
        json resp = json::parse(res->body, nullptr, false);
        try {
            return resp.at("choices").at(0).at("message").at("content").get<string>();
        } catch (const json::exception&) {
            cerr << "[proxy] unexpected reply: " << res->body << endl;
            return "";
        }
    }
    cerr << "[proxy] no answer from " << g_host << ":" << g_port << " ("
         << (res ? "HTTP " + to_string(res->status) + " " + res->body
                 : httplib::to_string(res.error())) << ")" << endl;
    return "";
}

// ===================== GTP Main Loop =====================

int main(int argc, char** argv) {
    for (int i = 1; i + 1 < argc; i += 2) {
        const string flag = argv[i];
        if (flag == "--host") g_host = argv[i + 1];
        else if (flag == "--port") g_port = atoi(argv[i + 1]);
        else if (flag == "--model") g_model = argv[i + 1];
        else cerr << "[proxy] ignoring unknown option " << flag << endl;
    }

    ios_base::sync_with_stdio(false);
    cin.tie(NULL);

    Board board;
    string line;

    while (getline(cin, line)) {
        line = trim(line);
        if (line.empty()) continue;

        stringstream ss(line);
        string cmd;
        ss >> cmd;
        for (auto& ch : cmd) ch = static_cast<char>(tolower(ch));

        if (cmd == "name") {
            cout << "= Qwen3-Go-v6b\n\n";
        }
        else if (cmd == "version") {
            cout << "= 3.0\n\n";
        }
        else if (cmd == "protocol_version") {
            cout << "= 2\n\n";
        }
        else if (cmd == "list_commands") {
            cout << "= name\nversion\nprotocol_version\nboardsize\n"
                    "clear_board\nplay\ngenmove\nkomi\nknown_command\nshowprompt\nquit\n\n";
        }
        else if (cmd == "known_command") {
            string qcmd;
            ss >> qcmd;
            for (auto& ch : qcmd) ch = static_cast<char>(tolower(ch));
            bool known = (qcmd == "name" || qcmd == "version" ||
                          qcmd == "protocol_version" || qcmd == "list_commands" ||
                          qcmd == "boardsize" || qcmd == "clear_board" ||
                          qcmd == "play" || qcmd == "genmove" ||
                          qcmd == "komi" || qcmd == "known_command" ||
                          qcmd == "showprompt" ||
                          qcmd == "quit");
            cout << "= " << (known ? "true" : "false") << "\n\n";
        }
        else if (cmd == "boardsize") {
            int size = 9;
            ss >> size;
            if (size != 9) {
                cout << "? unacceptable size\n\n";
            } else {
                board.clear();
                cout << "=\n\n";
            }
        }
        else if (cmd == "clear_board") {
            board.clear();
            cout << "=\n\n";
        }
        else if (cmd == "komi") {
            // Accept and ignore — the model doesn't use komi.
            cout << "=\n\n";
        }
        else if (cmd == "play") {
            string color, coord;
            ss >> color >> coord;
            if (board.play(color, coord)) {
                cout << "=\n\n";
            } else {
                cout << "? illegal move\n\n";
            }
        }
        else if (cmd == "genmove") {
            string color;
            ss >> color;
            string full_reply = ask_local_llm(board, color);
            string best = extract_move(full_reply);
            string reasoning = strip_think_tags(full_reply);
            if (!reasoning.empty())
                cerr << "[Qwen3] " << reasoning << endl;
            if (best.empty()) {
                cerr << "[proxy] no readable move in the answer, passing instead" << endl;
                best = "pass";
            }
            if (!board.play(color, best, true)) {
                cerr << "[proxy] illegal move " << best << ", passing instead" << endl;
                best = "pass";
                board.play(color, best);
            }
            cout << "= " << best << "\n\n";
        }
        else if (cmd == "showprompt") {
            // Debugging: the exact messages genmove would send, as one JSON line.
            string color;
            ss >> color;
            cout << "= " << json({{"system", SYSTEM_PROMPT},
                                  {"user", board.build_user_prompt(color)}}).dump() << "\n\n";
        }
        else if (cmd == "quit") {
            cout << "=\n\n";
            break;
        }
        else {
            cout << "? unknown command\n\n";
        }

        cout.flush();
    }
    return 0;
}

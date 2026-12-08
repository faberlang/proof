#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <unistd.h>

#ifndef AT_EMPTY_PATH
#define AT_EMPTY_PATH 0x1000
#endif

extern char **environ;

static const char *REAL_FABER = "/opt/faber/bin-real/faber";
static const char *ARM_FILE = "/etc/faber-trial-arm";

static void read_arm(char *buf, size_t cap) {
    snprintf(buf, cap, "full");
    FILE *f = fopen(ARM_FILE, "r");
    if (!f) return;
    if (fgets(buf, (int)cap, f)) {
        size_t n = strlen(buf);
        while (n > 0 && (buf[n - 1] == '\n' || buf[n - 1] == '\r' || buf[n - 1] == ' ' || buf[n - 1] == '\t')) {
            buf[--n] = '\0';
        }
        if (n == 0) snprintf(buf, cap, "full");
    }
    fclose(f);
}

static bool is_blocked_cmd(const char *arm, const char *cmd) {
    if (!cmd) return false;
    if (strcmp(arm, "no-skills") == 0) {
        return strcmp(cmd, "skill") == 0;
    }
    if (strcmp(arm, "diagnostics-only") == 0) {
        return strcmp(cmd, "skill") == 0 ||
               strcmp(cmd, "doc") == 0 ||
               strcmp(cmd, "explain") == 0 ||
               strcmp(cmd, "corpus") == 0;
    }
    return false;
}

static bool line_mentions_blocked(const char *arm, const char *trimmed) {
    static const char *no_skills_cmds[] = {"skill", NULL};
    static const char *diag_only_cmds[] = {"skill", "doc", "explain", "corpus", NULL};
    const char **cmds = NULL;
    if (strcmp(arm, "no-skills") == 0) cmds = no_skills_cmds;
    else if (strcmp(arm, "diagnostics-only") == 0) cmds = diag_only_cmds;
    else return false;

    for (int i = 0; cmds[i] != NULL; i++) {
        size_t clen = strlen(cmds[i]);
        if (strncmp(trimmed, cmds[i], clen) == 0 &&
            (trimmed[clen] == ' ' || trimmed[clen] == '\t' || trimmed[clen] == '\0' || trimmed[clen] == '\n')) {
            return true;
        }
        char needle[64];
        snprintf(needle, sizeof(needle), "faber %s", cmds[i]);
        if (strstr(trimmed, needle) != NULL) {
            return true;
        }
    }
    return false;
}

static void filter_stream(FILE *in, FILE *out, const char *arm) {
    char *line = NULL;
    size_t cap = 0;
    ssize_t nread;
    bool skip_section = false;
    bool strip_banner = (strcmp(arm, "no-help-banner") == 0 || strcmp(arm, "diagnostics-only") == 0);

    while ((nread = getline(&line, &cap, in)) != -1) {
        const char *trimmed = line;
        while (*trimmed == ' ' || *trimmed == '\t') trimmed++;
        bool is_blank = (*trimmed == '\n' || *trimmed == '\r' || *trimmed == '\0');
        bool is_indented = (line[0] == ' ' || line[0] == '\t');

        if (strip_banner) {
            if (strncmp(trimmed, "New to Faber?", 13) == 0 ||
                strncmp(trimmed, "LLM Guidance:", 13) == 0) {
                skip_section = true;
                continue;
            }
            if (skip_section) {
                if (!is_blank && !is_indented) {
                    skip_section = false;
                } else {
                    continue;
                }
            }
        }
        if (line_mentions_blocked(arm, trimmed)) {
            continue;
        }
        fwrite(line, 1, (size_t)nread, out);
    }
    free(line);
    fflush(out);
}

static void exec_real_dropped(int real_fd, int argc, char **argv) {
    gid_t rgid = getgid();
    if (setresgid(rgid, rgid, rgid) != 0) {
        perror("setresgid");
        _exit(126);
    }
    char **new_argv = calloc((size_t)argc + 1, sizeof(char *));
    if (!new_argv) _exit(126);
    new_argv[0] = "faber";
    for (int i = 1; i < argc; i++) new_argv[i] = argv[i];
    new_argv[argc] = NULL;

    syscall(SYS_execveat, real_fd, "", new_argv, environ, AT_EMPTY_PATH);
    perror("execveat");
    _exit(126);
}

int main(int argc, char **argv) {
    char arm[64];
    read_arm(arm, sizeof(arm));

    /* Open real binary path handle using setgid faberexec, then drop egid immediately */
    int real_fd = open(REAL_FABER, O_PATH | O_CLOEXEC);
    if (real_fd < 0) {
        perror("open faber-real");
        return 126;
    }

    gid_t rgid = getgid();
    if (setresgid(rgid, rgid, rgid) != 0) {
        perror("setresgid");
        return 126;
    }

    if (strcmp(arm, "full") == 0) {
        exec_real_dropped(real_fd, argc, argv);
    }

    /* Inspect first positional subcommand (and second if first is "help") */
    const char *sub = NULL;
    const char *sub2 = NULL;
    bool has_help_flag = false;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--") == 0) break;
        if (argv[i][0] == '-') {
            if (!sub && (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0)) {
                has_help_flag = true;
            }
        } else {
            if (!sub) sub = argv[i];
            else if (!sub2) {
                sub2 = argv[i];
                break;
            }
        }
    }

    if (is_blocked_cmd(arm, sub)) {
        fprintf(stderr, "error: unrecognized subcommand '%s'\n", sub);
        return 2;
    }
    if (sub && strcmp(sub, "help") == 0 && is_blocked_cmd(arm, sub2)) {
        fprintf(stderr, "error: unrecognized subcommand '%s'\n", sub2);
        return 2;
    }

    bool is_top_help = (argc == 1) ||
                       (!sub && has_help_flag) ||
                       (sub && strcmp(sub, "help") == 0 && !sub2);

    if (!is_top_help) {
        exec_real_dropped(real_fd, argc, argv);
    }

    int out_pipe[2];
    int err_pipe[2];
    if (pipe(out_pipe) != 0 || pipe(err_pipe) != 0) {
        perror("pipe");
        return 126;
    }

    pid_t pid = fork();
    if (pid < 0) {
        perror("fork");
        return 126;
    }
    if (pid == 0) {
        close(out_pipe[0]);
        close(err_pipe[0]);
        dup2(out_pipe[1], STDOUT_FILENO);
        dup2(err_pipe[1], STDERR_FILENO);
        close(out_pipe[1]);
        close(err_pipe[1]);
        exec_real_dropped(real_fd, argc, argv);
    }

    close(out_pipe[1]);
    close(err_pipe[1]);
    FILE *fout = fdopen(out_pipe[0], "r");
    FILE *ferr = fdopen(err_pipe[0], "r");
    if (fout) {
        filter_stream(fout, stdout, arm);
        fclose(fout);
    }
    if (ferr) {
        filter_stream(ferr, stderr, arm);
        fclose(ferr);
    }

    int status = 0;
    if (waitpid(pid, &status, 0) < 0) return 1;
    if (WIFEXITED(status)) return WEXITSTATUS(status);
    return 1;
}

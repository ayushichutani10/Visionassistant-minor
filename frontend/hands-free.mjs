// A session consists of independent recognition turns, never continuous recognition.
export function createHandsFreeSession({ onTimeout, restart }) {
  let active = false;
  let inactivity;
  let pending;
  let silentTurns = 0;
  let timeout = 30000;

  function clearInactivity() {
    clearTimeout(inactivity);
    inactivity = undefined;
  }

  function awaitCommand() {
    if (active && inactivity === undefined) {
      const timer = setTimeout(() => {
        if (active && inactivity === timer) onTimeout();
      }, timeout);
      inactivity = timer;
    }
  }

  function end() {
    active = false;
    clearInactivity();
    clearTimeout(pending);
    pending = undefined;
  }

  return {
    get active() { return active; },
    start(limit) {
      end();
      active = true;
      timeout = limit;
      silentTurns = 0;
      awaitCommand();
    },
    awaitCommand,
    commandReceived() {
      clearInactivity();
      silentTurns = 0;
    },
    retrySilence() { return ++silentTurns <= 8; },
    schedule() {
      if (!active || pending !== undefined) return;
      const timer = setTimeout(() => {
        if (pending !== timer) return;
        pending = undefined;
        if (active) restart();
      }, 140);
      pending = timer;
    },
    end
  };
}

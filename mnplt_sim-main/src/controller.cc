#include "controller.h"

void mnplt::conctrl(const Robot& r, Wrapper& w) {
  // w.ctrl(1) = 10.0 * (0.0 - w.qm(1)) + 10.0 * (-w.um(1));
  // w.ctrl(0) = 10.0 * (0.0 - w.qm(0)) + 10.0 * (-w.um(0));
  // w.ctrl(2) = 1.0 * (1.0 - w.qm(2)) + 0.5 * (-w.um(2));
  // w.ctrl(3) = 10.0 * (0.0 - w.qm(3)) + 10.0 * (-w.um(3));
  w.ctrl(1) = 0.2 * std::sin(w.time);
  w.ctrl(2) = 0.2 * std::sin(1.5 * w.time);
}

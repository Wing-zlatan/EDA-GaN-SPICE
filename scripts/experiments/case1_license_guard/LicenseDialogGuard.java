import java.awt.Component;
import java.awt.Container;
import java.awt.Dialog;
import java.awt.Window;
import java.lang.instrument.Instrumentation;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.nio.file.StandardOpenOption;
import java.util.ArrayList;
import java.util.Collections;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Set;
import javax.swing.AbstractButton;
import javax.swing.JLabel;
import javax.swing.JOptionPane;
import javax.swing.SwingUtilities;
import javax.swing.Timer;
import javax.swing.text.JTextComponent;

public final class LicenseDialogGuard {
    private static Path log;
    private static final Set<Window> seen = Collections.newSetFromMap(new IdentityHashMap<Window, Boolean>());

    public static void premain(String argument, Instrumentation unused) {
        log = Paths.get(argument);
        SwingUtilities.invokeLater(() -> {
            Timer timer = new Timer(2000, event -> inspect());
            timer.start();
            record("started", "", "Own JVM dialogs only; acknowledgements preserve licensing checks");
        });
    }

    private static void collect(Component component, StringBuilder text, List<AbstractButton> buttons) {
        if (component instanceof JLabel) text.append(((JLabel) component).getText()).append(' ');
        if (component instanceof JTextComponent) text.append(((JTextComponent) component).getText()).append(' ');
        if (component instanceof JOptionPane) text.append(String.valueOf(((JOptionPane) component).getMessage())).append(' ');
        if (component instanceof AbstractButton) buttons.add((AbstractButton) component);
        if (component instanceof Container) {
            for (Component child : ((Container) component).getComponents()) collect(child, text, buttons);
        }
    }

    private static void inspect() {
        for (Window window : Window.getWindows()) {
            if (!(window instanceof Dialog) || !window.isShowing() || seen.contains(window)) continue;
            Dialog dialog = (Dialog) window;
            String title = String.valueOf(dialog.getTitle());
            String lowerTitle = title.toLowerCase(Locale.ROOT);
            if (!(lowerTitle.contains("license") || lowerTitle.contains("licence") || title.contains("许可"))) continue;
            StringBuilder text = new StringBuilder();
            List<AbstractButton> buttons = new ArrayList<>();
            collect(window, text, buttons);
            String message = text.toString();
            String lower = (title + " " + message).toLowerCase(Locale.ROOT);
            seen.add(window);
            // 只确认错误提示，不接受协议、改变授权设置或访问其他进程窗口。
            boolean agreement = lower.contains("agreement") || lower.contains("terms") || lower.contains("purchase") || lower.contains("同意") || lower.contains("协议") || lower.contains("购买");
            boolean error = lower.contains("error") || lower.contains("fail") || lower.contains("cannot") || lower.contains("unable") || lower.contains("错误") || lower.contains("失败") || lower.contains("无法");
            // 已观察到的到期提醒会阻塞gRPC启动，确认它不改变许可证有效期。
            boolean expiryNotice = lowerTitle.equals("license warning")
                && lower.matches("(?s).*license will be out of date in [0-9]+ days\\..*");
            if (!agreement && (error || expiryNotice)) {
                for (AbstractButton button : buttons) {
                    String label = String.valueOf(button.getText()).trim().replace("&", "");
                    if (button.isEnabled() && (label.equalsIgnoreCase("OK") || label.equalsIgnoreCase("Close") || label.equals("确定") || label.equals("关闭"))) {
                        record("acknowledge", title, message + " | button=" + label);
                        button.doClick();
                        return;
                    }
                }
            }
            record("needs_attention", title, message);
        }
    }

    private static String quote(String text) {
        return "\"" + text.replace("\\", "\\\\").replace("\"", "\\\"").replace("\n", "\\n").replace("\r", "\\r").replace("\t", "\\t") + "\"";
    }

    private static void record(String action, String title, String message) {
        String row = "{\"time_ms\":" + System.currentTimeMillis() + ",\"action\":" + quote(action) + ",\"title\":" + quote(title) + ",\"message\":" + quote(message) + "}\n";
        try {
            Files.createDirectories(log.getParent());
            Files.write(log, row.getBytes(StandardCharsets.UTF_8), StandardOpenOption.CREATE, StandardOpenOption.APPEND);
        } catch (java.io.IOException error) {
            System.err.println("LicenseDialogGuard log error: " + error);
        }
    }
}

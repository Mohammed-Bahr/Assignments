package com.example.myapplicationlab2;

import android.content.Intent;
import android.os.Bundle;
import android.view.Menu;
import android.view.MenuInflater;
import android.view.MenuItem;
import android.widget.Button;
import android.widget.Toast;

import androidx.annotation.NonNull;
import androidx.appcompat.app.AlertDialog;
import androidx.appcompat.app.AppCompatActivity;
import androidx.appcompat.app.AppCompatDelegate;
import androidx.core.os.LocaleListCompat;

public class MainActivity extends AppCompatActivity {

    private static final String[] LANGUAGE_LABELS = {"English", "Español", "Français"};
    private static final String[] LANGUAGE_TAGS = {"en", "es", "fr"};

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        setTitle(R.string.app_name);
        setContentView(R.layout.activity_main);

        Button btnExample1 = findViewById(R.id.btn_example_1);
        Button btnExample2 = findViewById(R.id.btn_example_2);
        Button btnChangeLanguage = findViewById(R.id.btn_change_language);

        btnExample1.setOnClickListener(v ->
                startActivity(new Intent(MainActivity.this, RelativeFormActivity.class)));
        btnExample2.setOnClickListener(v ->
                startActivity(new Intent(MainActivity.this, OverlapDemoActivity.class)));
        btnChangeLanguage.setOnClickListener(v -> showLanguageDialog());
    }

    private void showLanguageDialog() {
        new AlertDialog.Builder(this)
                .setTitle(R.string.btn_change_language)
                .setItems(LANGUAGE_LABELS, (dialog, which) -> {
                    LocaleListCompat appLocale = LocaleListCompat.forLanguageTags(LANGUAGE_TAGS[which]);
                    AppCompatDelegate.setApplicationLocales(appLocale);
                })
                .show();
    }

    @Override
    public boolean onCreateOptionsMenu(Menu menu) {
        MenuInflater inflater = getMenuInflater();
        inflater.inflate(R.menu.main_menu, menu);
        return super.onCreateOptionsMenu(menu);
    }

    @Override
    public boolean onOptionsItemSelected(@NonNull MenuItem item) {
        int id = item.getItemId();
        if (id == R.id.action_search) {
            openSearch();
            return true;
        } else if (id == R.id.action_settings) {
            openSettings();
            return true;
        }
        return super.onOptionsItemSelected(item);
    }

    public void openSearch() {
        Toast.makeText(MainActivity.this, "search", Toast.LENGTH_LONG).show();
    }

    public void openSettings() {
        Intent intent = new Intent(this, ChildActivity.class);
        startActivity(intent);
    }
}
